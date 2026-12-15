"""Analytical, dependency-free FSDPTurbo memory estimator."""
from dataclasses import asdict
from collections import defaultdict
from math import ceil
from .config import Config, DTYPE, GIB
from .layout import group_layouts, Mesh
from .events import Timeline
from .operators import layer_memory, quant_bytes
from .scheduler import GroupRun, NativeFSDPScheduler, CustomFSDPScheduler

class MemoryEstimator:
    def __init__(self,config:Config):
        self.c=config.validate()

    def estimate_rank(self,rank,include_timeline=True):
        c=self.c; m,p,t,o,h=c.model,c.parallel,c.training,c.memory,c.hardware
        groups=group_layouts(c,rank); mesh=Mesh.from_config(c)
        scheduler=NativeFSDPScheduler() if p.implementation=="native" else CustomFSDPScheduler(p.custom_shared_layer_hook)
        names=[g for g in groups if g!="root"]
        # Root params gathered at model entry and held through whole forward/backward.
        period=(2*len(names)+8)*10
        end=period*t.accumulation_steps+40
        opt_at=end-30
        tl=Timeline(h.allocation_alignment)
        dtype=DTYPE[t.storage_dtype]; comp=DTYPE[t.compute_dtype]; grad=DTYPE[t.grad_dtype]; opt=DTYPE[t.optimizer_dtype]
        stat={}; group_info=[]; total_optim=0; total_param=0
        def put(id,size,cat,group,start,stop,device="HBM",source="",stream="compute"):
            tl.interval(id,size,cat,group,start,stop,device,source,stream)
        for g,ls in groups.items():
            n=sum(x.local for x in ls); full=sum(x.full for x in ls)
            degree=ls[0].degree; replica=ls[0].replica_degree
            # EFSDP model uses bf16 param compute and fp32 reduce (reviewed fork).
            cb=2 if ls[0].param.kind=="expert" else comp
            rb=4 if ls[0].param.kind=="expert" else DTYPE[t.reduce_dtype]
            padded=sum(x.padded_elements for x in ls)
            ag=sum(quant_bytes(x.pre_fsdp_shape,o.quant_block,o.scale_bytes) if o.low_precision_ag and x.param.quantizable else x.padded_elements*cb for x in ls)
            quant=sum(quant_bytes(x.pre_fsdp_shape,o.quant_block,o.scale_bytes) for x in ls if x.param.quantizable) if o.quantization=="mxfp8" else sum(x.full for x in ls if x.param.quantizable) if o.quantization=="w8a16" else 0
            optimizer=n*(t.optimizer_states*opt+(4 if t.master_weight else 0))
            total_optim+=optimizer; total_param+=n*dtype
            stat[g]=(n,full,degree,replica,cb,rb,padded,ag,quant,optimizer)
            put("param:"+g,n*dtype,"parameter",g,0,end,"HOST" if o.cpu_offload else "HBM","layout.py")
            put("optim:"+g,optimizer,"optimizer",g,0 if t.steady_state else opt_at,end,"HOST" if o.swap_optimizer or o.cpu_offload else "HBM","AdamW state assumption")
            group_info.append({"group":g,"local_elements":n,"unsharded_elements":full,"padded_elements":padded,"shard_degree":degree,"replicate_degree":replica,"compute_bytes_per_element":cb,"reduce_bytes_per_element":rb})
        indexes={}
        for g in names:
            hook=scheduler.hook(g); indexes[g]=sum(1 for x in indexes if scheduler.hook(x)==hook)
        first_grad={}; last_bwd={}
        for micro in range(t.accumulation_steps):
            origin=micro*period
            fwd_end=origin+(len(names)+2)*10
            bwd_start=fwd_end+10
            bwd_end=origin+period-5
            fwd=[]; bwd=[]
            for phase,order,offset,depth,target in [("fwd",names,origin+10,p.forward_prefetch,fwd),("bwd",list(reversed(names)),bwd_start,p.backward_prefetch,bwd)]:
                # implicit prefetch one candidate when explicit prefetching off
                lead=max(1,depth)
                for i,g in enumerate(order):
                    start=offset+i*10
                    target.append(GroupRun(g,scheduler.hook(g),scheduler.context(g,indexes[g]),start,start+8,micro,phase,max(offset-2,start-lead*10-2)))
            def weigh(r,release,keep_until=None):
                g=r.name; n,full,degree,replica,cb,rb,pad,ag,q,optim=stat[g]
                prefix=f"{micro}:{r.phase}:{g}"
                if degree>1:
                    agtime=r.prefetch_at
                    put(prefix+":ag_in",ceil(ag/degree),"allgather_input",g,agtime,r.start+0.25,source="FSDP collective estimate",stream=f"ag{r.ctx}")
                    put(prefix+":ag_out",ag,"allgather_output",g,agtime,max(r.start+0.5,release),source="param_group.wait_for_unshard",stream=f"ag{r.ctx}")
                    put(prefix+":param",full*cb,"unsharded_weight",g,r.start+0.25,keep_until or r.end,source="FSDP unshard/reshard")
                elif o.cpu_offload or cb!=dtype:
                    put(prefix+":param",full*cb,"unsharded_weight",g,r.start-0.25,keep_until or r.end,source="degree=1 copy/cast")
                if degree>1 or o.cpu_offload:
                    put(prefix+":collective_ws",h.collective_workspace_bytes,"workspace",g,r.prefetch_at,r.start+0.5,stream=f"ag{r.ctx}")
                if q and not (o.quant_cache and r.phase=="bwd"):
                    # LP AG already includes weight+scale but candidate compute-layout copy is counted separately.
                    until=(next((x.end for x in bwd if x.name==g),bwd_end) if o.quant_cache and r.phase=="fwd" else r.end)
                    put(prefix+":quant",q,"quant_weight",g,r.start+0.5,until,source="quantization layout conversion assumption")
            for i,r in enumerate(fwd):
                weigh(r,scheduler.ag_release(fwd,i,fwd_end),None if p.reshard_after_forward else next(x.end for x in bwd if x.name==r.name))
            for i,r in enumerate(bwd):
                if p.reshard_after_forward: weigh(r,min(bwd_end,r.start+0.5))
                elif not o.quant_cache and stat[r.name][8]:
                    put(f"{micro}:bwd:{r.name}:quant",stat[r.name][8],"quant_weight",r.name,r.start,r.end)
            # Root group spans the network; one root restoration per phase (or retained).
            root_runs=[GroupRun("root","root",0,origin+1,fwd_end,micro,"fwd",origin)]
            if p.reshard_after_forward: root_runs.append(GroupRun("root","root",0,bwd_start-2,bwd_end,micro,"bwd",fwd_end))
            for r in root_runs:
                weigh(r,r.start+1,bwd_end if not p.reshard_after_forward else None)
            all_bwd=bwd+[GroupRun("root","root",0,bwd_end-2,bwd_end,micro,"bwd",bwd_end-3)]
            for i,r in enumerate(all_bwd):
                g=r.name; n,full,degree,replica,cb,rb,pad,ag,q,optim=stat[g]
                prefix=f"{micro}:bwd:{g}"; sync=t.sync_each_microstep or micro==t.accumulation_steps-1
                last_bwd[g]=r.end
                if sync:
                    first_grad.setdefault(g,r.end+0.25)
                    put(prefix+":fullgrad",full*cb,"unsharded_gradient",g,r.end-2,r.end+0.25,source="autograd gradient")
                    if degree>1:
                        hold=max(r.end+0.5,scheduler.rs_release(all_bwd,i,bwd_end+2))
                        put(prefix+":rsin",pad*rb,"reduce_scatter_input",g,r.end,hold,source="param_group.post_backward",stream=f"rs{r.ctx}")
                        put(prefix+":rsout",ceil(pad/degree)*rb,"reduce_scatter_output",g,r.end,hold,stream=f"rs{r.ctx}")
                    if replica>1:
                        put(prefix+":ar",ceil(pad/degree)*rb,"allreduce",g,r.end+0.25,r.end+0.75,source="HSDP candidate buffer",stream=f"ar{r.ctx}")
                else:
                    # Unsynced gradient accumulated once per group across microsteps.
                    if micro==0:
                        final_time=(t.accumulation_steps-1)*period+r.end-origin+0.25
                        put("accum:"+g,full*rb,"accumulated_full_gradient",g,r.end-2,final_time,source="no_sync gradient retention")
            for l in range(m.layers):
                layer=f"layers.{l}"; fr=[r for r in fwd if r.name==layer or r.name.startswith(layer+".")]
                br=[r for r in bwd if r.name==layer or r.name.startswith(layer+".")]
                fs=min(r.start for r in fr); fe=max(r.end for r in fr); bs=min(r.start for r in br); be=max(r.end for r in br)
                mem=layer_memory(c,l,rank); save=mem.boundary if o.recompute else mem.saved
                prefix=f"{micro}:layer:{l}"
                if o.swap_activation:
                    out=fe+1; reload=max(out,bs-1-o.swap_prefetch*5)
                    put(prefix+":saved_first",save,"saved_activation",layer,fs,out,source="activation swap out")
                    put(prefix+":host",save,"saved_activation",layer,fe,be,"HOST","swap activation candidate")
                    put(prefix+":saved_reload",save,"saved_activation",layer,reload,be,source="activation swap in")
                else: put(prefix+":saved",save,"saved_activation",layer,fs,be,source="analytical activation")
                if o.recompute:
                    # Saved internal tensors regenerated in backward; baseline includes boundary.
                    put(prefix+":recompute",max(0,mem.saved-mem.boundary),"recompute_activation",layer,bs,be,source="checkpoint candidate")
                for phase,start,stop in [("fwd",fs,fe),("bwd",bs,be)]:
                    for label,size in [("operator_temp",mem.temporary),("cp_buffer",mem.cp_buffer),("ep_buffer",mem.ep_buffer),("tp_buffer",mem.tp_buffer),("quant_activation",mem.quant_buffer),("workspace",h.workspace_bytes)]:
                        put(prefix+":"+phase+":"+label,size,label,layer,start,stop,source="operator analytical candidate")
            logits=min(t.batch*t.seq//p.cp,o.chunk_loss or t.batch*t.seq//p.cp)*m.vocab*DTYPE[o.logits_dtype]
            put(f"{micro}:logits",logits,"logits","lm_head",fwd_end-1,bwd_start+1,source="chunked head assumption")
        for g,at in first_grad.items():
            n=stat[g][0]
            put("grad:"+g,n*grad,"gradient",g,at,opt_at+10,"HOST" if o.cpu_offload else "HBM",source="sharded gradient")
        if (o.swap_optimizer or o.cpu_offload) and total_optim:
            budget=min(total_optim,o.optimizer_batch_bytes)
            stages=max(1,ceil(total_optim/budget))
            # Batch model uses fixed staging window; no iteration over parameters needed.
            put("optimizer:staging",min(total_optim,budget*(2 if o.swap_optimizer_prefetch else 1)),"optimizer_staging","optimizer",opt_at,opt_at+10,source="bounded candidate staging")
            if o.cpu_offload: put("optimizer:param_grad",min(total_param+sum(stat[g][0]*grad for g in stat),budget*2),"optimizer_staging","optimizer",opt_at,opt_at+10)
        # Example fused/foreach workspace, user supplies measured per-op workspace separately.
        put("optimizer:workspace",h.workspace_bytes,"workspace","optimizer",opt_at,opt_at+10)
        result=tl.sweep(include_timeline)
        peak=result["peak_allocated_bytes"]
        result.update(rank=rank,mesh=mesh.coords(rank),groups=group_info,
                      peak_reserved_estimate_bytes=ceil(peak*(1+h.reserve_overhead)),
                      peak_device_estimate_bytes=ceil(peak*(1+h.reserve_overhead)+h.runtime_gib*GIB))
        result["fits_estimated_capacity"]=result["peak_device_estimate_bytes"]<=h.capacity_gib*GIB
        return result

    def estimate(self,ranks=None,include_timeline=True):
        ranks=list(range(self.c.parallel.world_size)) if ranks is None else list(ranks)
        if not ranks: raise ValueError("at least one rank required")
        # First pass does not retain all timelines in memory.
        summaries=[]; peak=None
        for r in ranks:
            s=self.estimate_rank(r,False)
            summaries.append({k:s[k] for k in ("rank","peak_allocated_bytes","peak_host_bytes","peak_device_estimate_bytes","fits_estimated_capacity")})
            if peak is None or s["peak_allocated_bytes"]>peak["peak_allocated_bytes"]: peak=s
        if include_timeline: peak=self.estimate_rank(peak["rank"],True)
        return {"config":asdict(self.c),"worst_rank":peak,"rank_summaries":summaries,
                "time_unit":"abstract ticks (not measured latency)",
                "warnings":["Analytical prototype, not an exact FSDPTurbo trace; verify against target commit and runtime.",
                            "Generic decoder/GQA/SwiGLU shapes; no model-specific MLA/GDN/vision/VP or KCP.",
                            "Group scheduling, activation saves, dispatcher multipliers, LP AG padding/cache, and offload windows are candidate assumptions.",
                            "Reserved/device estimates use configurable overhead, not a real caching allocator simulation.",
                            "No initialization/checkpoint peaks, exact alias detection, kernel-specific workspace or actual routing trace.",
                            "CPU offload optimizer staging and chunk loss assume bounded staging and chunked head respectively; validate your implementation."]}
