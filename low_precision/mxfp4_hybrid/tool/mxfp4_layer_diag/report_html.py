"""Self-contained interactive HTML report generator for mxfp4-layer-diag."""
# ruff: noqa: E501

from __future__ import annotations

import html
import json

from .model_adapter import ModelTopology
from .profiler import LayerProfile, RecipeEvalResult
from .selector import DiagnosisRecommendation, format_env_script


def render_html_report(
    topology: ModelTopology,
    profiles: list[LayerProfile],
    shootout: list[RecipeEvalResult],
    rec: DiagnosisRecommendation,
) -> str:
    """Generate a single-file, zero-external-dependency HTML diagnostic dashboard."""
    env_text = format_env_script(rec, topology.model_name)
    data_payload = {
        "topology": topology.summary_dict(),
        "profiles": [p.to_dict() for p in profiles],
        "shootout": [r.to_dict() for r in shootout],
        "recommendation": rec.to_dict(),
    }
    payload_json = json.dumps(data_payload, ensure_ascii=False).replace("</", "<\\/")

    bf16_str = ", ".join(f"L{x}" for x in rec.down_bf16_layers) if rec.down_bf16_layers else "无"
    fp8_str = ", ".join(f"L{x}" for x in rec.full_fp8_layers) if rec.full_fp8_layers else "无"
    alg_str = f"RHT={rec.rht_block} + CX" if rec.use_cx else f"RHT={rec.rht_block}"

    rationale_html = "".join(f"<li>{html.escape(r)}</li>" for r in rec.rationale)

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<title>MXFP4 量化回退层诊断报告 — {html.escape(topology.model_name)}</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: "Microsoft YaHei", "PingFang SC", "Segoe UI", -apple-system, sans-serif;
    background: #F8FAFC;
    color: #0F172A;
    padding: 24px 32px;
    line-height: 1.5;
  }}
  .container {{ max-width: 1480px; margin: 0 auto; display: flex; flex-direction: column; gap: 20px; }}
  .header {{
    background: linear-gradient(135deg, #0B2A5B 0%, #1E3A8A 100%);
    color: #FFFFFF;
    border-radius: 14px;
    padding: 22px 28px;
    box-shadow: 0 4px 14px rgba(11, 42, 91, 0.16);
  }}
  .header h1 {{ font-size: 24px; font-weight: 800; }}
  .header .sub {{ margin-top: 6px; font-size: 13.5px; color: #CBD5E1; }}
  .cards {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; }}
  .card {{
    background: #FFFFFF;
    border: 1.5px solid #E2E8F0;
    border-radius: 12px;
    padding: 15px 18px;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
  }}
  .card-label {{ font-size: 12px; font-weight: 700; color: #64748B; text-transform: uppercase; }}
  .card-val {{ margin-top: 4px; font-size: 22px; font-weight: 800; color: #0B2A5B; }}
  .card-val.green {{ color: #15803D; }}
  .card-val.orange {{ color: #C2410C; }}
  .card-sub {{ margin-top: 3px; font-size: 12px; color: #475569; }}

  .panel {{
    background: #FFFFFF;
    border: 1.5px solid #CBD5E1;
    border-radius: 12px;
    padding: 18px 22px;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
  }}
  .panel h2 {{ font-size: 16px; font-weight: 800; color: #0B2A5B; margin-bottom: 12px; }}

  /* Layer strip */
  .strip-row {{ display: flex; align-items: center; gap: 3px; margin-bottom: 5px; overflow-x: auto; }}
  .strip-lbl {{ width: 115px; flex-shrink: 0; font-size: 12px; font-weight: 700; color: #334155; text-align: right; padding-right: 8px; }}
  .cell {{
    min-width: 24px; flex: 1; height: 22px; border-radius: 4px;
    display: flex; align-items: center; justify-content: center;
    font-size: 10.5px; font-weight: 800; font-family: Consolas, monospace;
  }}
  .c-idx {{ background: transparent; color: #475569; height: 16px; }}
  .c-idx-fb {{ color: #C2410C; font-weight: 900; }}
  .c-fp4 {{ background: #22C55E; color: #FFF; }}
  .c-dn  {{ background: #0284C7; color: #FFF; }}
  .c-bf16 {{ background: #EA580C; color: #FFF; }}
  .c-fp8 {{ background: #7C3AED; color: #FFF; }}
  .c-gdn {{ background: #FED7AA; color: #7C2D12; }}
  .c-attn {{ background: #FDBA74; color: #7C2D12; }}

  /* SVG bar chart */
  .chart-wrap {{ width: 100%; overflow-x: auto; }}
  svg.bar-svg {{ width: 100%; min-width: 720px; height: 240px; display: block; }}

  /* Tables */
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
  thead th {{ background: #0B2A5B; color: #FFF; padding: 8px 10px; text-align: right; font-weight: 700; }}
  thead th:first-child, thead th:nth-child(2) {{ text-align: left; }}
  tbody td {{ padding: 7px 10px; border-top: 1px solid #E2E8F0; text-align: right; font-family: Consolas, "Microsoft YaHei", monospace; }}
  tbody td:first-child, tbody td:nth-child(2) {{ text-align: left; font-family: "Microsoft YaHei", sans-serif; }}
  tbody tr:nth-child(even) {{ background: #F8FAFC; }}
  tbody tr.row-fb {{ background: #FFF7ED; font-weight: 700; }}
  tbody tr.row-fp8 {{ background: #F5F3FF; font-weight: 700; }}
  tbody tr.row-best {{ background: #F0FDF4; font-weight: 700; }}

  .pill {{ display: inline-block; padding: 2px 7px; border-radius: 5px; font-size: 11px; font-weight: 800; }}
  .p-bf16 {{ background: #EA580C; color: #FFF; }}
  .p-fp8  {{ background: #7C3AED; color: #FFF; }}
  .p-ok   {{ background: #DCFCE7; color: #166534; }}

  pre.env-box {{
    background: #0F172A; color: #E2E8F0; padding: 14px 18px; border-radius: 10px;
    font-family: Consolas, "Cascadia Mono", monospace; font-size: 12.5px; overflow-x: auto;
    line-height: 1.55;
  }}
  ul.rat {{ padding-left: 20px; font-size: 13px; color: #1E293B; }}
  ul.rat li {{ margin-bottom: 4px; }}
</style>
</head>
<body>
<div class="container">
  <div class="header">
    <h1>MXFP4 / 混合低比特量化敏感层离线诊断报告</h1>
    <div class="sub">
      模型：<b>{html.escape(topology.model_name)}</b> ({html.escape(topology.arch_class)}) ｜
      层数：<b>{topology.num_layers}</b> ｜
      架构：<b>{"MoE (" + str(topology.num_experts) + " experts, top-" + str(topology.num_experts_per_tok) + ")" if topology.is_moe else "Dense"}</b> ｜
      量化核心算法：<b>{alg_str}</b>
    </div>
  </div>

  <div class="cards">
    <div class="card">
      <div class="card-label">推荐生产方案</div>
      <div class="card-val green">{html.escape(rec.recommended_recipe)}</div>
      <div class="card-sub">gate_up=MXFP4({alg_str}), down={rec.recommended_down_prec.upper()}</div>
    </div>
    <div class="card">
      <div class="card-label">自动识别 down_proj 回退层 (BF16)</div>
      <div class="card-val orange">{html.escape(bf16_str)}</div>
      <div class="card-sub">共 {len(rec.down_bf16_layers)} / {topology.num_layers} 层 ({len(rec.down_bf16_layers) / max(1, topology.num_layers) * 100:.1f}%)</div>
    </div>
    <div class="card">
      <div class="card-label">整层回退 MXFP8 (FULL_FP8)</div>
      <div class="card-val">{html.escape(fp8_str)}</div>
      <div class="card-sub">共 {len(rec.full_fp8_layers)} / {topology.num_layers} 层</div>
    </div>
    <div class="card">
      <div class="card-label">低比特覆盖率 (Routed / MLP)</div>
      <div class="card-val green">{(1.0 - len(rec.down_bf16_layers) / max(1, topology.num_layers) / 3.0) * 100:.1f}%</div>
      <div class="card-sub">0 PTQ 校准数据，训推 100% 原生一致</div>
    </div>
  </div>

  <div class="panel">
    <h2>1. 全层量化策略分布图（自动诊断结果）</h2>
    <div id="layer-strip"></div>
  </div>

  <div class="panel">
    <h2>2. 逐层因果敏感度柱状图（单层 down_proj 量化导致的端到端 Logits KL）</h2>
    <div class="chart-wrap"><svg id="kl-chart" class="bar-svg"></svg></div>
  </div>

  <div class="panel" id="shootout-panel">
    <h2>3. 整网端到端配方对决（Recipe Shootout，对比 BF16 Teacher）</h2>
    <table id="shootout-tbl">
      <thead>
        <tr><th>配方名称</th><th>配置说明</th><th>KL_fwd</th><th>KL_rev</th><th>Top-1 翻转率</th><th>PPL 比值</th><th>耗时</th></tr>
      </thead>
      <tbody></tbody>
    </table>
  </div>

  <div class="panel">
    <h2>4. 诊断依据与可直接粘贴的环境变量配置（recommended_env.sh）</h2>
    <ul class="rat">{rationale_html}</ul>
    <pre class="env-box" style="margin-top:12px;">{html.escape(env_text)}</pre>
  </div>

  <div class="panel">
    <h2>5. 逐层完整指标明细（按层号）</h2>
    <table id="layer-tbl">
      <thead>
        <tr>
          <th>Layer</th><th>决策 / 原因</th><th>DN W4A4 KL</th><th>DN W4A8 KL</th><th>GU W4A4 KL</th>
          <th>DN Outlier (Max/RMS)</th><th>DN SQNR (MXFP4)</th><th>DN SQNR (R32+CX)</th><th>z_MAD</th>
        </tr>
      </thead>
      <tbody></tbody>
    </table>
  </div>
</div>

<script>
const DATA = {payload_json};

// 1. Layer strip
(function renderStrip() {{
  const root = document.getElementById("layer-strip");
  const fbSet = new Set(DATA.recommendation.down_bf16_layers);
  const fp8Set = new Set(DATA.recommendation.full_fp8_layers);
  const dnTxt = DATA.recommendation.recommended_down_prec === "mxfp4" ? "4" : "8";
  const rows = [
    {{ label: "层号 Layer", fn: (p) => [p.layer_id, "c-idx" + (fbSet.has(p.layer_id) ? " c-idx-fb" : "")] }},
    {{ label: "Token Mixer", fn: (p) => [p.layer_type === "linear_attn" ? "G" : "A", p.layer_type === "linear_attn" ? "c-gdn" : "c-attn"] }},
    {{ label: "gate_up_proj", fn: (p) => fp8Set.has(p.layer_id) ? ["8", "c-fp8"] : ["4", "c-fp4"] }},
    {{ label: "down_proj", fn: (p) => fbSet.has(p.layer_id) ? ["BF", "c-bf16"] : (fp8Set.has(p.layer_id) ? ["8", "c-fp8"] : [dnTxt, "c-dn"]) }},
  ];
  for (const r of rows) {{
    const d = document.createElement("div"); d.className = "strip-row";
    const l = document.createElement("div"); l.className = "strip-lbl"; l.textContent = r.label;
    d.appendChild(l);
    for (const p of DATA.profiles) {{
      const [txt, cls] = r.fn(p);
      const c = document.createElement("div"); c.className = "cell " + cls; c.textContent = txt;
      d.appendChild(c);
    }}
    root.appendChild(d);
  }}
}})();

// 2. KL Bar Chart
(function renderChart() {{
  const svg = document.getElementById("kl-chart");
  const profs = DATA.profiles;
  const decs = DATA.recommendation.layer_decisions;
  const fbSet = new Set(DATA.recommendation.down_bf16_layers);
  const W = Math.max(960, profs.length * 26 + 80), H = 240, padL = 56, padR = 20, padT = 22, padB = 34;
  svg.setAttribute("viewBox", `0 0 ${{W}} ${{H}}`);
  const vals = profs.map((p, i) => (p.kl_rev_dn_w4a4 > 0 ? p.kl_rev_dn_w4a4 : decs[i].down_score));
  const maxV = Math.max(...vals, 1e-6) * 1.15;
  const bw = (W - padL - padR) / profs.length;

  let htmlStr = `<line x1="${{padL}}" y1="${{H - padB}}" x2="${{W - padR}}" y2="${{H - padB}}" stroke="#94A3B8" stroke-width="1.2"/>`;
  for (let g = 0; g <= 4; g++) {{
    const y = padT + (H - padT - padB) * (1 - g / 4);
    const v = maxV * g / 4;
    htmlStr += `<line x1="${{padL}}" y1="${{y}}" x2="${{W - padR}}" y2="${{y}}" stroke="#E2E8F0" stroke-dasharray="3 3"/>`;
    htmlStr += `<text x="${{padL - 6}}" y="${{y + 4}}" text-anchor="end" font-size="10" fill="#64748B" font-family="Consolas">${{v.toExponential(1)}}</text>`;
  }}
  profs.forEach((p, i) => {{
    const v = vals[i];
    const bh = (v / maxV) * (H - padT - padB);
    const x = padL + i * bw + 3;
    const y = H - padB - bh;
    const isFb = fbSet.has(p.layer_id);
    const fill = isFb ? "#EA580C" : "#0284C7";
    htmlStr += `<rect x="${{x}}" y="${{y}}" width="${{Math.max(4, bw - 6)}}" height="${{bh}}" rx="3" fill="${{fill}}"><title>L${{p.layer_id}}: ${{v.toFixed(6)}}</title></rect>`;
    if (isFb) {{
      htmlStr += `<text x="${{x + (bw - 6)/2}}" y="${{Math.max(12, y - 4)}}" text-anchor="middle" font-size="10" font-weight="800" fill="#C2410C">L${{p.layer_id}}</text>`;
    }}
    htmlStr += `<text x="${{x + (bw - 6)/2}}" y="${{H - 12}}" text-anchor="middle" font-size="9.5" fill="${{isFb ? '#C2410C' : '#475569'}}" font-weight="${{isFb ? '800' : '400'}}">${{p.layer_id}}</text>`;
  }});
  svg.innerHTML = htmlStr;
}})();

// 3. Shootout table
(function renderShootout() {{
  const tbody = document.querySelector("#shootout-tbl tbody");
  if (!DATA.shootout.length) {{
    document.getElementById("shootout-panel").style.display = "none";
    return;
  }}
  const recDown = DATA.recommendation.recommended_down_prec;
  for (const r of DATA.shootout) {{
    const tr = document.createElement("tr");
    if (r.name.includes("Auto_") && r.down_prec === recDown) tr.className = "row-best";
    tr.innerHTML = `<td><b>${{r.name}}</b></td><td>${{r.description}}</td><td>${{r.kl_fwd.toFixed(5)}}</td><td><b>${{r.kl_rev.toFixed(5)}}</b></td><td>${{(r.top1_flip*100).toFixed(2)}}%</td><td>${{r.ppl_ratio.toFixed(4)}}</td><td>${{r.elapsed_sec.toFixed(1)}}s</td>`;
    tbody.appendChild(tr);
  }}
}})();

// 4. Layer table
(function renderLayers() {{
  const tbody = document.querySelector("#layer-tbl tbody");
  DATA.profiles.forEach((p, i) => {{
    const d = DATA.recommendation.layer_decisions[i];
    const tr = document.createElement("tr");
    if (d.action === "BF16_DOWN_FALLBACK") tr.className = "row-fb";
    else if (d.action === "FULL_FP8_FALLBACK") tr.className = "row-fp8";
    const pill = d.action === "BF16_DOWN_FALLBACK"
      ? `<span class="pill p-bf16">BF16 回退</span>`
      : (d.action === "FULL_FP8_FALLBACK" ? `<span class="pill p-fp8">FP8 整层</span>` : `<span class="pill p-ok">量化</span>`);
    const rsn = d.reasons.length ? " — " + d.reasons.join("; ") : "";
    tr.innerHTML = `<td><b>L${{p.layer_id}}</b> (${{p.layer_type}})</td><td>${{pill}}${{rsn}}</td>` +
      `<td>${{p.kl_rev_dn_w4a4.toFixed(5)}}</td><td>${{p.kl_rev_dn_w4a8.toFixed(5)}}</td><td>${{p.kl_rev_gu_w4a4.toFixed(5)}}</td>` +
      `<td>${{p.dn_act_max_over_rms.toFixed(1)}}x</td><td>${{p.dn_act_sqnr_mxfp4.toFixed(1)}} dB</td><td>${{p.dn_act_sqnr_r32_cx.toFixed(1)}} dB</td><td>${{d.down_z_mad.toFixed(2)}}</td>`;
    tbody.appendChild(tr);
  }});
}})();
</script>
</body>
</html>
"""
