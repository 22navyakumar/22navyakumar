"""Generate theme-adaptive SVG assets for the 22navyakumar GitHub profile README.

All numbers come from the public repos' result files:
  qwen3-vl-efficiency/results/kv_compression_summary.csv
  workload-aware-tensorRT/results/e1_partitioning/sweep.csv
"""
import csv, os, sys
from collections import defaultdict

SRC = sys.argv[1]
OUT = sys.argv[2]
os.makedirs(OUT, exist_ok=True)

FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"

# Light / dark tokens (reference palette). GitHub renders <img> SVGs with
# prefers-color-scheme following the viewer's theme.
STYLE = f"""
<style>
  .bg {{ fill:#ffffff; stroke:#d0d7de; }}
  .t1 {{ fill:#191919; font-family:{FONT}; }}
  .t2 {{ fill:#666666; font-family:{FONT}; }}
  .grid {{ stroke:#e6e6e6; stroke-width:1; }}
  .axis {{ stroke:#bdbdbd; stroke-width:1; }}
  .s1 {{ fill:#257de0; }}
  .s2 {{ fill:#f47230; }}
  .s3 {{ fill:#00b894; }}
  .ref {{ fill:#b5b5b5; }}
  .refline {{ stroke:#8a8a8a; stroke-width:1.5; stroke-dasharray:4 4; }}
  .box {{ fill:#f6f8fa; stroke:#d0d7de; }}
  .boxhl {{ fill:#eaf3fd; stroke:#257de0; }}
  .arrow {{ stroke:#8a8a8a; stroke-width:1.5; fill:none; }}
  .arrowhead {{ fill:#8a8a8a; }}
  .accent {{ fill:#257de0; }}
  @media (prefers-color-scheme: dark) {{
    .bg {{ fill:#0d1117; stroke:#30363d; }}
    .t1 {{ fill:#efefef; }}
    .t2 {{ fill:#9c9c9c; }}
    .grid {{ stroke:#262b31; }}
    .axis {{ stroke:#484f58; }}
    .s1 {{ fill:#338ced; }}
    .s2 {{ fill:#e76624; }}
    .s3 {{ fill:#00a888; }}
    .ref {{ fill:#5a5f66; }}
    .refline {{ stroke:#8b949e; }}
    .box {{ fill:#161b22; stroke:#30363d; }}
    .boxhl {{ fill:#0f2440; stroke:#338ced; }}
    .arrow {{ stroke:#8b949e; }}
    .arrowhead {{ fill:#8b949e; }}
    .accent {{ fill:#338ced; }}
  }}
</style>"""


def svg(w, h, body, title):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
            f'viewBox="0 0 {w} {h}" role="img" aria-label="{title}">\n<title>{title}</title>{STYLE}\n'
            f'<rect class="bg" x="0.5" y="0.5" width="{w-1}" height="{h-1}" rx="12"/>\n{body}\n</svg>\n')


def text(x, y, s, cls="t1", size=13, weight=400, anchor="start"):
    return (f'<text class="{cls}" x="{x}" y="{y}" font-size="{size}" '
            f'font-weight="{weight}" text-anchor="{anchor}">{s}</text>')


def hbar(x, y, w, h, cls):
    """Horizontal bar, 4px rounded data end, square at the baseline."""
    r = min(4, w / 2, h / 2)
    return (f'<path class="{cls}" d="M{x},{y} H{x+w-r} Q{x+w},{y} {x+w},{y+r} '
            f'V{y+h-r} Q{x+w},{y+h} {x+w-r},{y+h} H{x} Z"/>')


def write(name, content):
    with open(os.path.join(OUT, name), "w") as f:
        f.write(content)
    print("wrote", name)


# ---------------------------------------------------------------- banner
def banner():
    W, H = 880, 170
    b = []
    b.append(text(40, 70, "Navya Kumar", size=36, weight=700))
    b.append(text(40, 102, "ML inference &amp; performance engineering · graduate student @ NYU",
                  cls="t2", size=16))
    chips = ["Torch-TensorRT · CUDA Graphs", "KV-cache compression", "JAX / XLA kernels",
             "GPU · TPU benchmarking", "Serving on K8s"]
    x = 40
    for c in chips:
        w = 12 + len(c.replace("&amp;", "&")) * 6.6 + 12
        b.append(f'<rect class="box" x="{x}" y="122" width="{w:.0f}" height="28" rx="14"/>')
        b.append(text(x + w / 2, 141, c, cls="t1", size=12.5, anchor="middle"))
        x += w + 8
    b.append(f'<rect class="accent" x="0.5" y="20" width="5" height="90" rx="2"/>')
    write("banner.svg", svg(W, H, "\n".join(b), "Navya Kumar: ML inference and performance engineering"))


def highlights():
    """Hero-number tiles. Every value is traceable to a result file or report."""
    tiles = [
        ("6.6×", "faster than PyTorch eager", "DistilBERT as one TensorRT", "engine · A100, FP16"),
        ("9.5×", "faster Sum-Check prover", "my JAX rewrite of the", "32-bit prover · CPU"),
        ("510×", "CPU → GPU speedup", "Sum-Check in JAX (team)", "RTX PRO 6000"),
        ("1.5×", "slower prefill, not faster", "H2O KV compression at 50%", "vs. no compression · Qwen3-VL"),
    ]
    W, H = 880, 150
    tw, gap, x0 = 205, 12, 14
    b = []
    for i, (big, l1, l2, l3) in enumerate(tiles):
        x = x0 + i * (tw + gap)
        b.append(f'<rect class="box" x="{x}" y="14" width="{tw}" height="{H-28}" rx="10"/>')
        b.append(text(x + 16, 58, big, size=32, weight=700))
        b.append(text(x + 16, 82, l1, size=13, weight=600))
        b.append(text(x + 16, 102, l2, cls="t2", size=11.5))
        b.append(text(x + 16, 118, l3, cls="t2", size=11.5))
    write("highlights.svg", svg(W, H, "\n".join(b), "Headline inference results"))


# ---------------------------------------------------------------- qwen chart
def qwen():
    rows = list(csv.DictReader(open(os.path.join(SRC, "qwen3-vl-efficiency/results/kv_compression_summary.csv"))))
    get = {(r["dataset"], r["method"], r["compression_ratio"]): r for r in rows if r["compression_ratio"]}
    pre = lambda m, cr: float(get[("mmmu", m, cr)]["mean_prefill_ms"])
    lat = [("No compression (cr = 0)", pre("streaming", "0.0"), "ref"),
           ("H2O, cr = 0  (stats overhead)", pre("h2o", "0.0"), "s2"),
           ("H2O, cr = 0.5  (“2× faster”)", pre("h2o", "0.5"), "s1")]

    # mean accuracy delta (pp) vs each method's own cr=0, averaged over datasets, at cr=0.5
    ds = sorted({r["dataset"] for r in rows})
    def delta(m, cr):
        return 100 * sum(float(get[(d, m, cr)]["accuracy"]) - float(get[(d, m, "0.0")]["accuracy"]) for d in ds) / len(ds)
    acc = [(m, delta(m, "0.5")) for m in ["h2o", "pyramid", "snapkv", "streaming"]]
    names = {"h2o": "H2O", "pyramid": "PyramidKV", "snapkv": "SnapKV", "streaming": "StreamingLLM"}

    W, H = 880, 360
    b = [text(28, 40, "Qwen3-VL-4B · training-free KV-cache compression", size=18, weight=700),
         text(28, 62, "84-run sweep · 4 benchmarks (DocVQA, MathVista, MMMU, RealWorldQA) · A100 40GB", cls="t2", size=13)]

    # Panel A: prefill latency on MMMU
    px, pw, top = 28, 400, 100
    b.append(text(px, top, "Prefill latency on MMMU (ms, lower is better)", size=14, weight=600))
    lx = px + 205  # bar origin
    scale = (pw - 205 - 50) / 400
    for k in range(0, 401, 100):
        gx = lx + k * scale
        b.append(f'<line class="grid" x1="{gx}" y1="{top+14}" x2="{gx}" y2="{top+150}"/>')
        b.append(text(gx, top + 166, str(k), cls="t2", size=11, anchor="middle"))
    for i, (lab, v, cls) in enumerate(lat):
        y = top + 26 + i * 42
        b.append(text(lx - 10, y + 17, lab, cls="t1", size=12.5, anchor="end"))
        b.append(hbar(lx, y, v * scale, 26, cls))
        b.append(text(lx + v * scale + 6, y + 18, f"{v:.0f}", cls="t1", size=12.5, weight=600))
    b.append(f'<line class="axis" x1="{lx}" y1="{top+14}" x2="{lx}" y2="{top+150}"/>')
    b.append(text(px, top + 196, "The quoted 2× speedup only recovers H2O’s own overhead:", cls="t2", size=12.5))
    b.append(text(px, top + 214, "it is still slower than not compressing at all.", cls="t2", size=12.5))

    # Panel B: accuracy delta at cr = 0.5 (diverging around 0)
    qx = 470
    b.append(text(qx, top, "Accuracy change at 50% KV compression (pp)", size=14, weight=600))
    zx = qx + 110 + 150  # zero line
    sc = 150 / 6  # 6 pp spans 150 px
    for k in range(-6, 3, 2):
        gx = zx + k * sc
        b.append(f'<line class="grid" x1="{gx}" y1="{top+14}" x2="{gx}" y2="{top+186}"/>')
        b.append(text(gx, top + 202, f"{k:+d}" if k else "0", cls="t2", size=11, anchor="middle"))
    for i, (m, v) in enumerate(acc):
        y = top + 24 + i * 40
        b.append(text(qx + 100, y + 17, names[m], cls="t1", size=12.5, anchor="end"))
        w = abs(v) * sc
        if v >= 0:
            b.append(hbar(zx, y, w, 24, "s1"))
            b.append(text(zx + w + 6, y + 17, f"{v:+.1f}", size=12.5, weight=600))
        else:
            b.append(f'<g transform="translate({2*zx},0) scale(-1,1)">{hbar(zx, y, w, 24, "s2")}</g>')
            b.append(text(zx - w - 6, y + 17, f"{v:+.1f}", size=12.5, weight=600, anchor="end"))
    b.append(f'<line class="axis" x1="{zx}" y1="{top+14}" x2="{zx}" y2="{top+186}"/>')

    b.append(text(28, H - 16, "Mean over 4 benchmarks, vs. each method’s own cr = 0 run · n = 50 per cell (MMMU 30), "
                  "95% CIs ≈ ±10 pp", cls="t2", size=11.5))
    write("qwen-kv.svg", svg(W, H, "\n".join(b), "Qwen3-VL KV-cache compression results"))


# ---------------------------------------------------------------- TensorRT chart
def trt():
    rows = {r["config_id"]: r for r in csv.DictReader(open(os.path.join(
        SRC, "workload-aware-tensorRT/results/e1_partitioning/sweep.csv")))}
    ms = lambda c: float(rows[c]["median_ms"])
    nb = lambda c: int(float(rows[c]["n_boundaries"]))
    data = [("PyTorch eager", ms("b1_s128_eager"), None, "ref"),
            ("Torch-TensorRT, 1 engine", ms("b1_s128_mbs1_fast_none"), nb("b1_s128_mbs1_fast_none"), "s1"),
            ("GELU → PyTorch", ms("b1_s128_mbs1_fast_gelu"), nb("b1_s128_mbs1_fast_gelu"), "s2"),
            ("Attention → PyTorch", ms("b1_s128_mbs1_fast_attention"), nb("b1_s128_mbs1_fast_attention"), "s2"),
            ("LayerNorm → PyTorch", ms("b1_s128_mbs1_fast_layernorm"), nb("b1_s128_mbs1_fast_layernorm"), "s2")]
    eager = data[0][1]

    W, H = 880, 390
    b = [text(28, 40, "DistilBERT on Torch-TensorRT · what graph partitioning costs", size=18, weight=700),
         text(28, 62, "Median latency, batch 1 × 128 tokens, FP16, A100 40GB · forcing ops back to PyTorch "
              "splits the graph into many engines", cls="t2", size=13)]
    top, lx = 92, 230
    scale = (W - lx - 170) / 4.0
    for k in range(0, 5):
        gx = lx + k * scale
        b.append(f'<line class="grid" x1="{gx}" y1="{top}" x2="{gx}" y2="{top+200}"/>')
        b.append(text(gx, top + 218, f"{k} ms", cls="t2", size=11, anchor="middle"))
    for i, (lab, v, bnd, cls) in enumerate(data):
        y = top + 8 + i * 38
        b.append(text(lx - 10, y + 17, lab, size=12.5, anchor="end"))
        b.append(hbar(lx, y, v * scale, 26, cls))
        note = f"{v:.2f} ms"
        if bnd is not None:
            note += f"  ·  {eager / v:.1f}× vs eager  ·  {bnd} boundaries"
        b.append(text(lx + v * scale + 6, y + 18, note, size=12.5, weight=600 if i == 1 else 400))
    b.append(f'<line class="axis" x1="{lx}" y1="{top}" x2="{lx}" y2="{top+200}"/>')
    # legend
    lgx = 28
    for cls, lab in [("ref", "baseline"), ("s1", "single TensorRT engine"), ("s2", "partitioned (forced fallback)")]:
        b.append(f'<rect class="{cls}" x="{lgx}" y="{H-70}" width="12" height="12" rx="3"/>')
        b.append(text(lgx + 18, H - 60, lab, cls="t2", size=12))
        lgx += 18 + len(lab) * 6.6 + 24
    b.append(text(28, H - 22, "Boundaries track latency (Spearman 0.93) · CUDA Graphs recovers most of the "
                  "partitioning cost · 22 configs, 5 repeats each", cls="t2", size=11.5))
    write("tensorrt-partitioning.svg", svg(W, H, "\n".join(b), "Torch-TensorRT partitioning latency results"))


# ---------------------------------------------------------------- Aesthetic Hub architecture
def arch():
    W, H = 880, 360
    b = [text(28, 40, "Aesthetic Hub · MLOps platform on Chameleon Cloud", size=18, weight=700),
         text(28, 62, "Infrastructure as code → Kubernetes → GitOps model delivery with monitoring", cls="t2", size=13)]

    def box(x, y, w, h, title, sub, hl=False):
        out = [f'<rect class="{"boxhl" if hl else "box"}" x="{x}" y="{y}" width="{w}" height="{h}" rx="10"/>',
               text(x + w / 2, y + 24, title, size=13.5, weight=600, anchor="middle")]
        for j, s in enumerate(sub):
            out.append(text(x + w / 2, y + 44 + j * 17, s, cls="t2", size=11.5, anchor="middle"))
        return "\n".join(out)

    def arrow(x1, y1, x2, y2):
        import math
        a = math.atan2(y2 - y1, x2 - x1)
        hx, hy = x2 - 8 * math.cos(a), y2 - 8 * math.sin(a)
        p1 = (hx + 4.5 * math.sin(a), hy - 4.5 * math.cos(a))
        p2 = (hx - 4.5 * math.sin(a), hy + 4.5 * math.cos(a))
        return (f'<line class="arrow" x1="{x1}" y1="{y1}" x2="{hx}" y2="{hy}"/>'
                f'<polygon class="arrowhead" points="{x2},{y2} {p1[0]:.1f},{p1[1]:.1f} {p2[0]:.1f},{p2[1]:.1f}"/>')

    # row 1: provisioning
    y1 = 86
    b.append(box(28, y1, 170, 76, "Terraform", ["OpenStack VMs", "KVM@TACC"]))
    b.append(box(232, y1, 170, 76, "Ansible", ["node setup, K8s,", "ArgoCD bootstrap"]))
    b.append(box(436, y1, 416, 76, "Kubernetes cluster", ["Immich app (server, web, ML) · Postgres · Redis",
                                                          "HPA autoscaling · persistent volumes"], hl=True))
    b.append(arrow(198, y1 + 38, 232, y1 + 38))
    b.append(arrow(402, y1 + 38, 436, y1 + 38))

    # row 2: ML lifecycle
    y2 = 200
    b.append(box(28, y2, 170, 92, "Argo Workflows", ["train → evaluate", "cron + event triggers"]))
    b.append(box(232, y2, 170, 92, "MLflow + MinIO", ["experiment tracking,", "model registry, artifacts"]))
    b.append(box(436, y2, 240, 92, "GitOps rollout (ArgoCD + Helm)", ["staging → canary (10%)", "→ production · rollback"]))
    b.append(box(700, y2, 152, 92, "Observability", ["Prometheus", "Alertmanager · Grafana"]))
    b.append(arrow(198, y2 + 46, 232, y2 + 46))
    b.append(arrow(402, y2 + 46, 436, y2 + 46))
    b.append(arrow(644, y1 + 76, 644, y2))   # cluster hosts rollout
    b.append(arrow(776, y2, 776, y1 + 76))   # observability watches cluster

    b.append(text(28, H - 22, "Serving: ONNX aesthetic-scoring models (global + personalized MLP) on Triton, "
                  "with a backfill CronJob scoring the photo library", cls="t2", size=11.5))
    write("aesthetic-hub-architecture.svg", svg(W, H, "\n".join(b), "Aesthetic Hub MLOps architecture"))


# ---------------------------------------------------------------- Sum-Check chart
def sumcheck():
    # Source: Srijan1972/Sumcheck doc.md section 5 (commit 889809a by 22navyakumar),
    # vars16 base polynomials, CPU, median of 5 timed runs after 3 warm-ups.
    data = [("a", 0.68, 0.20), ("a·b", 2.12, 0.32), ("a·b + c", 3.43, 0.39), ("a·b·c", 4.28, 0.45)]
    W, H = 880, 400
    b = [text(28, 40, "Sum-Check prover in JAX · my rewrite of the 32-bit prover", size=18, weight=700),
         text(28, 62, "Median latency per polynomial, 16 variables, CPU · lower is better", cls="t2", size=13)]
    top, lx = 92, 120
    scale = (W - lx - 200) / 4.5
    for k in range(0, 5):
        gx = lx + k * scale
        b.append(f'<line class="grid" x1="{gx}" y1="{top}" x2="{gx}" y2="{top+212}"/>')
        b.append(text(gx, top + 230, f"{k} ms", cls="t2", size=11, anchor="middle"))
    for i, (lab, base, opt) in enumerate(data):
        y = top + 6 + i * 52
        b.append(text(lx - 12, y + 26, lab, size=14, weight=600, anchor="end"))
        b.append(hbar(lx, y, base * scale, 20, "ref"))
        b.append(text(lx + base * scale + 6, y + 15, f"{base:.2f} ms", cls="t2", size=12))
        b.append(hbar(lx, y + 22, opt * scale, 20, "s1"))
        b.append(text(lx + opt * scale + 6, y + 37, f"{opt:.2f} ms  ·  {base/opt:.1f}× faster", size=12.5, weight=600))
    b.append(f'<line class="axis" x1="{lx}" y1="{top}" x2="{lx}" y2="{top+212}"/>')
    lgx = 28
    for cls, lab in [("ref", "original prover"), ("s1", "my optimized prover")]:
        b.append(f'<rect class="{cls}" x="{lgx}" y="{H-62}" width="12" height="12" rx="3"/>')
        b.append(text(lgx + 18, H - 52, lab, cls="t2", size=12))
        lgx += 18 + len(lab) * 6.6 + 24
    b.append(text(28, H - 22, "All t-points vectorized in one tensor · additive MLE trick replaces modular multiplies · "
                  "one fused 64-bit reduction · 60/60 cases pass", cls="t2", size=11.5))
    write("sumcheck-speedup.svg", svg(W, H, "\n".join(b), "Sum-Check prover speedup"))


# ---------------------------------------------------------------- multi-tenant scheduler chart
def sched():
    import json
    d = json.load(open(os.path.join(SRC, "llm-strategy-shift-detection/results/phase2_mixed_3tenant_load1.5.json")))
    names = [("fcfs", "FCFS"), ("priority", "Static priority"), ("wfq", "Weighted fair"), ("drf", "DRF"),
             ("partition", "Equal partition"), ("nash", "Nash bargaining (ours)")]
    tenants = [("chat", "s1"), ("code", "s2"), ("batch", "s3")]
    rows = []
    for key, lab in names:
        runs = d["policies"][key]["runs"]
        att = [sum(r["tenants"][t]["slo_attainment"] for r in runs) / len(runs) for t, _ in tenants]
        tps = d["policies"][key]["aggregate"]["output_tokens_per_s"]["mean"]
        rows.append((lab, att, tps))
    W, H = 880, 500
    b = [text(28, 40, "Multi-tenant LLM serving · who meets their latency SLO?", size=18, weight=700),
         text(28, 62, "Share of each tenant’s requests within SLO at 1.5× load · continuous-batching simulator, "
              "Llama-2-7B on A100 (roofline costs) · 10 seeds", cls="t2", size=13)]
    top, lx = 96, 200
    plotw = 480
    for k in range(0, 11, 2):
        gx = lx + k / 10 * plotw
        b.append(f'<line class="grid" x1="{gx}" y1="{top-6}" x2="{gx}" y2="{top+6*50}"/>')
        b.append(text(gx, top + 6 * 50 + 16, f"{k*10}%", cls="t2", size=11, anchor="middle"))
    b.append(text(lx + plotw + 30, top - 10, "output tok/s", cls="t2", size=11.5))
    for i, (lab, att, tps) in enumerate(rows):
        y = top + i * 50
        ours = "ours" in lab
        b.append(text(lx - 12, y + 26, lab, size=13, weight=700 if ours else 400, anchor="end"))
        for j, ((t, cls), a) in enumerate(zip(tenants, att)):
            yy = y + j * 13
            b.append(hbar(lx, yy, a * plotw, 11, cls))
        b.append(text(lx + plotw + 30, y + 26, f"{tps:.0f}", size=13, weight=700 if ours else 400))
    b.append(f'<line class="axis" x1="{lx}" y1="{top-6}" x2="{lx}" y2="{top+6*50}"/>')
    lgx = 28
    for (t, cls), lab in zip(tenants, ["chat (tight SLO)", "code", "batch (loose SLO)"]):
        b.append(f'<rect class="{cls}" x="{lgx}" y="{H-70}" width="12" height="12" rx="3"/>')
        b.append(text(lgx + 18, H - 60, lab, cls="t2", size=12))
        lgx += 18 + len(lab) * 6.6 + 24
    b.append(text(28, H - 24, "Synthetic simulator results, not a production engine · bargaining sits between DRF and the "
                  "equal partition; it does not beat static priority here", cls="t2", size=11.5))
    write("scheduler-slo.svg", svg(W, H, "\n".join(b), "Multi-tenant LLM scheduler SLO attainment"))


banner(); highlights(); qwen(); trt(); arch(); sumcheck(); sched()
