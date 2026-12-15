"""Approximate per-group scheduling policies, not a torch runtime trace."""
from dataclasses import dataclass

@dataclass(frozen=True)
class GroupRun:
    name: str
    hook: str
    ctx: int
    start: float
    end: float
    micro: int
    phase: str
    prefetch_at: float

class NativeFSDPScheduler:
    def context(self,group,index): return 0
    def hook(self,group): return group
    def ag_release(self,runs,i,phase_end):
        # Model implicit copy-out retention to next group's copy-out.
        return min(phase_end,max(runs[i].start+0.5,runs[i+1].start+0.5)) if i+1<len(runs) else phase_end
    def rs_release(self,runs,i,phase_end):
        return min(phase_end,runs[i+1].end+0.5) if i+1<len(runs) else phase_end

class CustomFSDPScheduler(NativeFSDPScheduler):
    def __init__(self,shared=True): self.shared=shared
    def context(self,group,index): return index if self.shared else 0
    def hook(self,group): return ".".join(group.split(".")[:2]) if self.shared and group.startswith("layers.") else group
    def ag_release(self,runs,i,phase_end):
        current=runs[i]
        for r in runs[i+1:]:
            if r.hook!=current.hook or r.ctx==current.ctx:
                return min(phase_end,r.start+0.5)
        return phase_end
    def rs_release(self,runs,i,phase_end):
        current=runs[i]
        for r in runs[i+1:]:
            if r.hook!=current.hook or r.ctx==current.ctx:
                return min(phase_end,r.end+0.5)
        return phase_end
