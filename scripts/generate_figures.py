"""
Reproducible Publication-Grade Figure Generator for Shadow-Row Native MoE Sleep v2.
Reads directly from verified JSON logs in `results/` and writes 300-DPI PNG + vector PDF to `assets/`.
"""

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(REPO_ROOT, "results")
OUT_DIR = os.path.join(REPO_ROOT, "assets")
os.makedirs(OUT_DIR, exist_ok=True)

# Clean publication styling
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "legend.fontsize": 9.0,
})

C_OURS = "#1D4ED8"      # Deep royal blue
C_OURS_Q8 = "#0D9488"   # Teal
C_CALLM = "#D97706"     # Amber
C_PROTO = "#7C3AED"     # Violet
C_LORA = "#DC2626"      # Crimson
C_BASE = "#64748B"      # Slate gray
C_SFT = "#991B1B"       # Dark red


def load_json(name: str):
    with open(os.path.join(RES_DIR, name), "r", encoding="utf-8") as f:
        return json.load(f)


def make_fig1_pareto_200ood():
    w1 = load_json("results_workshop_w1.json")["methods"]
    s1 = load_json("results_phase2_step1.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7), gridspec_kw={"width_ratios": [1.05, 1.25]})

    # --- Panel A: OOD False Trigger Rate vs CLINC150 Accuracy Pareto Frontier ---
    pts = [
        ("Base\n(Zero-Shot)", w1["base_bf16"]["ood_false_pct"], w1["base_bf16"]["clinc_acc"], C_BASE, "s", 85, (1.8, -2.5)),
        ("CaLLM-Bounded\n(cap=2, No SSD)", w1["callm_bounded_no_ssd_shadow"]["ood_false_pct"], w1["callm_bounded_no_ssd_shadow"]["clinc_acc"], C_CALLM, "D", 95, (2.2, 2.2)),
        ("Raw-Prototype\n(Training-Free + SSD)", w1["raw_prototype_ssd"]["ood_false_pct"], w1["raw_prototype_ssd"]["clinc_acc"], C_PROTO, "^", 110, (2.2, -4.5)),
        ("LoRARetriever\n(Strict Thresh 0.33)", w1["loraretriever_strict_calib"]["ood_false_pct"], w1["loraretriever_strict_calib"]["clinc_acc"], C_LORA, "X", 110, (2.2, -2.5)),
        ("LoRARetriever\n(Default Thresh 0.06)", w1["loraretriever_default_0.06"]["ood_false_pct"], w1["loraretriever_default_0.06"]["clinc_acc"], C_LORA, "o", 105, (-16.0, -11.5)),
        ("Ours: Shadow-Row\nSleep v2 (BF16 & Q8)", w1["sleep_v2_bf16_base"]["ood_false_pct"], w1["sleep_v2_bf16_base"]["clinc_acc"], C_OURS, "*", 240, (2.4, -1.5)),
    ]

    # Connect LoRARetriever trade-off line
    ax1.plot(
        [w1["loraretriever_strict_calib"]["ood_false_pct"], w1["loraretriever_default_0.06"]["ood_false_pct"]],
        [w1["loraretriever_strict_calib"]["clinc_acc"], w1["loraretriever_default_0.06"]["clinc_acc"]],
        color=C_LORA, linestyle=":", linewidth=1.6, alpha=0.7, zorder=1,
    )
    ax1.annotate(
        "TF-IDF threshold\ntrade-off curve",
        xy=(28, 55), xytext=(23, 39),
        fontsize=8.5, color=C_LORA, style="italic",
        arrowprops=dict(arrowstyle="->", color=C_LORA, alpha=0.6, lw=1.0),
    )

    for lbl, x, y, col, mk, sz, (dx, dy) in pts:
        ax1.scatter([x], [y], c=col, marker=mk, s=sz, edgecolors="white", linewidths=0.8, zorder=4)
        weight = "bold" if "Ours" in lbl else "normal"
        ax1.annotate(lbl, xy=(x, y), xytext=(x + dx, y + dy), fontsize=8.8, fontweight=weight, color=col)

    # Ideal corner callout
    ax1.axvspan(-2.5, 4.0, ymin=0.74, ymax=0.98, color=C_OURS, alpha=0.07)
    ax1.set_xlim(-3.5, 66)
    ax1.set_ylim(8, 93)
    ax1.set_xlabel("OOD False-Trigger Rate on 200 Official OOD (%)  (Lower is Better)")
    ax1.set_ylabel("CLINC150 20-Class Continual Accuracy (%)")
    ax1.set_title("(a) Continual Accuracy vs. OOD Rejection Pareto Frontier")

    # --- Panel B: 4-Track Benchmark Comparison ---
    methods_b = [
        ("Base", [w1["base_bf16"]["squad_acc"], w1["base_bf16"]["clinc_acc"], w1["base_bf16"]["mmlu_150_acc"], w1["base_bf16"]["gsm8k_50_acc"]], C_BASE),
        ("Seq-SFT*", [s1["sequential_sft"]["squad_acc"], s1["sequential_sft"]["clinc_acc"], s1["sequential_sft"]["mmlu_acc"], s1["sequential_sft"]["gsm8k_acc"]], C_SFT),
        ("CaLLM-Bnd\n(No SSD)", [w1["callm_bounded_no_ssd_shadow"]["squad_acc"], w1["callm_bounded_no_ssd_shadow"]["clinc_acc"], w1["callm_bounded_no_ssd_shadow"]["mmlu_150_acc"], w1["callm_bounded_no_ssd_shadow"]["gsm8k_50_acc"]], C_CALLM),
        ("LoRARet.\n(Strict)", [w1["loraretriever_strict_calib"]["squad_acc"], w1["loraretriever_strict_calib"]["clinc_acc"], w1["loraretriever_strict_calib"]["mmlu_150_acc"], w1["loraretriever_strict_calib"]["gsm8k_50_acc"]], C_LORA),
        ("Ours\n(BF16+Q8)", [w1["sleep_v2_bf16_base"]["squad_acc"], w1["sleep_v2_bf16_base"]["clinc_acc"], w1["sleep_v2_bf16_base"]["mmlu_150_acc"], w1["sleep_v2_bf16_base"]["gsm8k_50_acc"]], C_OURS),
        ("Ours\n(Q8 Base)", [w1["sleep_v2_q8_base"]["squad_acc"], w1["sleep_v2_q8_base"]["clinc_acc"], w1["sleep_v2_q8_base"]["mmlu_150_acc"], w1["sleep_v2_q8_base"]["gsm8k_50_acc"]], C_OURS_Q8),
    ]
    tracks = ["SQuAD\n(Zero-Prior)", "CLINC150\n(20-Class)", "MMLU-150\n(18 Subj OOD)", "GSM8K-50\n(Math OOD)"]
    x = np.arange(len(tracks))
    w = 0.135
    for idx, (mname, vals, col) in enumerate(methods_b):
        offset = (idx - (len(methods_b) - 1) / 2.0) * w
        bars = ax2.bar(x + offset, vals, width=w, label=mname.replace("\n", " "), color=col, edgecolor="white", linewidth=0.5)
        if "Ours" in mname and "BF16" in mname:
            for b, v in zip(bars, vals):
                ax2.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_OURS)

    ax2.set_xticks(x)
    ax2.set_xticklabels(tracks)
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("(b) 10-Episode Public Benchmarks + 200-Item OOD (Qwen3-30B-A3B)")
    ax2.legend(ncol=3, loc="upper left", fontsize=7.8)
    fig.text(0.99, -0.02, "*Seq-SFT OOD measured on 50-item split (MMLU 0.0%, GSM8K 5.0%); all other methods evaluated on full 200-item OOD.", ha="right", fontsize=8.0, color="#475569")

    fig.tight_layout(pad=1.5)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT_DIR, f"fig1_pareto_200ood.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig2_lifelong_scaling():
    s2 = load_json("results_phase2_step2.json")
    curve = s2["lifelong_scaling_curve_24eps"]
    micro = s2["scale_1000_microbenchmark"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.4))

    # --- Panel A: 24-Episode Lifelong Scaling ---
    ns = [r["N_episodes"] for r in curve]
    hot_mb = [r["hot_vram_mb"] for r in curve]
    ssd_mb = [r["ssd_q8_pool_mb"] for r in curve]
    route = [r["route_top1_pct"] for r in curve]

    ax1.plot(ns, ssd_mb, marker="o", linewidth=2.2, color=C_OURS_Q8, label="NVMe SSD Pool (Q8, MB)")
    ax1.plot(ns, hot_mb, marker="s", linewidth=2.4, color=C_OURS, linestyle="--", label="Hot Expert VRAM (Capped O(1) = 120 MB)")
    ax1.fill_between(ns, 0, hot_mb, color=C_OURS, alpha=0.08)
    ax1.set_xlabel("Cumulative Consolidated Episodes (N)")
    ax1.set_ylabel("Expert Weight Footprint (MB)")
    ax1.set_ylim(0, 420)
    ax1.set_xticks(ns)

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.plot(ns, route, marker="^", linewidth=2.0, color=C_CALLM, label="Shadow Top-1 Routing (%)")
    ax1_r.set_ylabel("Shadow Routing Accuracy (%)", color=C_CALLM)
    ax1_r.tick_params(axis="y", labelcolor=C_CALLM)
    ax1_r.set_ylim(50, 108)
    ax1_r.grid(False)

    ax1.annotate("91.7% evicted to SSD\nRouting = 100.0% (24/24)\nMMLU OOD false = 0/30",
                 xy=(24, 362.2), xytext=(8.5, 285),
                 fontsize=8.5, bbox=dict(boxstyle="round,pad=0.35", fc="#F8FAFC", ec=C_OURS_Q8),
                 arrowprops=dict(arrowstyle="->", color=C_OURS_Q8))

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_r.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower right", fontsize=8.3)
    ax1.set_title("(a) 24-Episode Continual Scaling (max_hot = 2)")

    # --- Panel B: 1,000-Expert Microbenchmark ---
    mn = [r["N_experts"] for r in micro]
    svram = [r["shadow_vram_mb"] for r in micro]
    scan_ms = [r["shadow_scan_ms"] for r in micro]
    bf16_vram_mb = [n * 30.0 for n in mn]  # Naive resident BF16 experts without SSD paging!

    ax2.plot(mn, bf16_vram_mb, marker="x", linewidth=2.0, linestyle=":", color=C_LORA, label="Naive Resident BF16 Experts (MB)")
    ax2.plot(mn, svram, marker="o", linewidth=2.4, color=C_OURS, label="Shadow Router Rows Only (MB, 384x smaller)")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel("Number of Consolidated Sleep Experts (N, log scale)")
    ax2.set_ylabel("VRAM Footprint (MB, log scale)")
    ax2.set_ylim(0.4, 80000)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(mn, scan_ms, marker="D", linewidth=2.2, color=C_OURS_Q8, label="20-Layer Vectorized Scan Latency (ms)")
    ax2_r.set_ylabel("20-Layer Prefill Scan Latency (ms)", color=C_OURS_Q8)
    ax2_r.tick_params(axis="y", labelcolor=C_OURS_Q8)
    ax2_r.set_ylim(0, 4.5)
    ax2_r.grid(False)

    ax2.annotate("N = 1,000:\n78.2 MB VRAM (vs 30 GB)\n2.86 ms scan | 14.7 GB Q8 SSD",
                 xy=(1000, 78.2), xytext=(38, 220),
                 fontsize=8.4, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.35", fc="#EFF6FF", ec=C_OURS),
                 arrowprops=dict(arrowstyle="->", color=C_OURS))

    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=8.0)
    ax2.set_title("(b) 1,000-Expert Shadow-Row Compression & Latency")

    fig.tight_layout(pad=1.5)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT_DIR, f"fig2_lifelong_scaling.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig3_nvme_energy():
    w3 = load_json("results_workshop_w3_nvme_energy.json")
    reg = w3["measured_decode_regimes"]
    cmp = w3["static_moe_comparison"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.4))

    # --- Panel A: Measured APU Energy Overhead & Amortization across L_gen ---
    lens = ["32", "128", "256"]
    x = np.arange(len(lens))
    base_e = [reg[L]["base_only"]["energy_j_per_tok"] for L in lens]
    single_e = [reg[L]["ours_single_q8_15mb"]["energy_j_per_tok"] for L in lens]
    dual_e = [reg[L]["ours_multihop_dual_q8_30mb"]["energy_j_per_tok"] for L in lens]
    pct_single = [100.0 * (s - b) / b for s, b in zip(single_e, base_e)]
    pct_dual = [100.0 * (d - b) / b for d, b in zip(dual_e, base_e)]

    bw = 0.25
    ax1.bar(x - bw, base_e, width=bw, color=C_BASE, label="Base Only (0 MB NVMe)")
    b_s = ax1.bar(x, single_e, width=bw, color=C_OURS, label="Ours Single Q8 (15.1 MB Prefill, 0 MB Decode)")
    b_d = ax1.bar(x + bw, dual_e, width=bw, color=C_OURS_Q8, label="Ours Multi-Hop 2-Cold (30.1 MB Prefill, 0 MB Decode)")

    for bar, pct in zip(b_s, pct_single):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.15, f"+{pct:.1f}%", ha="center", fontsize=8.3, fontweight="bold", color=C_OURS)
    for bar, pct in zip(b_d, pct_dual):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.15, f"+{pct:.1f}%", ha="center", fontsize=8.0, color=C_OURS_Q8)

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"L = {L} tokens" for L in lens])
    ax1.set_ylim(0, 11.8)
    ax1.set_ylabel("Measured Strix Halo APU Energy (J / token)")
    ax1.set_title("(a) Live Hardware Energy Overhead (hwmon2 20 Hz)")
    ax1.legend(loc="lower right", fontsize=8.0)

    # --- Panel B: NVMe Read Volume per 256-Token Query (Log Scale) ---
    cats = [
        "Ours: Single Q8\n(Prefill 1x)",
        "Ours: Multi-Hop\n2-Cold (Prefill 1x)",
        "Static Qwen4\n(75% Hit, Per-Tok)",
        "Static Qwen3\n(75% Hit, Per-Tok)",
    ]
    vals_mb = [
        cmp["L256_ours_single_nvme_mb"],
        reg["256"]["ours_multihop_dual_q8_30mb"]["total_read_mb_mean"],
        cmp["L256_qwen4_static_75hit_nvme_gb"] * 1024.0,
        cmp["L256_qwen3_static_75hit_nvme_gb"] * 1024.0,
    ]
    cols = [C_OURS, C_OURS_Q8, C_CALLM, C_LORA]
    bars = ax2.bar(cats, vals_mb, color=cols, width=0.55, edgecolor="white")
    ax2.set_yscale("log")
    ax2.set_ylim(5, 400000)
    ax2.set_ylabel("NVMe Bytes Read per 256-Tok Query (MB, log scale)")
    ax2.set_title("(b) NVMe Read Volume vs. Static Per-Token MoE Offloading")

    labels_top = [
        f"{vals_mb[0]:.1f} MB\n(1x baseline)",
        f"{vals_mb[1]:.1f} MB\n(2x)",
        f"{vals_mb[2]/1024:.0f} GB\n(4,079x more!)",
        f"{vals_mb[3]/1024:.0f} GB\n(7,342x more!)",
    ]
    for b, lt, c in zip(bars, labels_top, cols):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.18, lt, ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=c)

    fig.tight_layout(pad=1.5)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT_DIR, f"fig3_nvme_energy.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig4_qwen4_multihop():
    s3 = load_json("results_phase2_step3_qwen4.json")
    w4 = load_json("results_workshop_w4_qwen4.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.5), gridspec_kw={"width_ratios": [1.05, 1.2]})

    # --- Panel A: Linear-Attn (15L) vs Indexed-Attn (5L) Gate Separation ---
    lb = s3["shadow_layer_breakdown"]
    ood110 = w4["ood_110_layer_breakdown"]
    groups = ["All 20 Layers\n(L20-L39)", "GatedDeltaNet\nLinear-Attn (15L)", "QSA Indexed\nFull-Attn (5L)"]
    keys = ["overall", "linear_attn", "indexed_attn"]
    diag_v = [lb[k]["diag_mean"] for k in keys]
    off_v = [lb[k]["off_diag_mean"] for k in keys]
    ood_mean_v = [ood110[k]["ood_mean"] for k in keys]
    ood_p95_v = [ood110[k]["ood_p95"] for k in keys]

    x = np.arange(len(groups))
    bw = 0.20
    b1 = ax1.bar(x - 1.5 * bw, diag_v, width=bw, color=C_OURS, label="Correct Episode Gate (Diag Mean)")
    ax1.bar(x - 0.5 * bw, off_v, width=bw, color=C_CALLM, label="Other Episode Gate (Off-Diag)")
    ax1.bar(x + 0.5 * bw, ood_mean_v, width=bw, color=C_BASE, label="110-OOD Gate Mean (0/110 false)")
    ax1.bar(x + 1.5 * bw, ood_p95_v, width=bw, color=C_LORA, alpha=0.75, label="110-OOD Gate p95")

    ax1.axhline(w4["gate_thresh"], color="#0F172A", linestyle="--", linewidth=1.3, label=f"Train-Only Threshold ({w4['gate_thresh']:.2f})")
    for b, v in zip(b1, diag_v):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}\n(30/30)", ha="center", fontsize=8.0, fontweight="bold", color=C_OURS)

    ax1.set_xticks(x)
    ax1.set_xticklabels(groups)
    ax1.set_ylim(0, 1.18)
    ax1.set_ylabel("Mean Top-3 Token Shadow Gate Score")
    ax1.set_title("(a) Qwen4-35B-A3B-FP8: Linear vs. Indexed Attn Routing")
    ax1.legend(loc="upper center", ncol=2, fontsize=7.6)

    # --- Panel B: Multi-Hop Causal Diagnosis & Fix (4/6 -> 6/6 Strict!) ---
    pa = w4["part_a_decode_ablations"]
    pb = w4["part_b_nullspace24"]
    conds = [
        "Base\nFP8",
        "Seq-SFT\n(FP8)",
        "A1: λ=8\nAdd 1.0",
        "A2: λ=8\nDamp 0.7",
        "A3: λ=8\nSoft Gate",
        "A4: λ=8\nTop1 Gate",
        "B1: λ=24\nAdd 1.0\n(HC Fix!)",
    ]
    mh_vals = [
        s3["base"]["multihop_acc_smart"],
        s3["sequential_sft"]["multihop_acc_smart"],
        pa["A1_dream_blend_1.0"]["multihop_pct"],
        pa["A2_dream_blend_0.70"]["multihop_pct"],
        pa["A3_shadow_active_cut0.25"]["multihop_pct"],
        pa["A4_shadow_top1_token_cut0.20"]["multihop_pct"],
        pb["B1_HC24_dream_blend_1.0"]["multihop_pct"],
    ]
    mh_counts = ["0/6", "1/6", "4/6", "4/6", "1/6", "4/6", "6/6\n(100%)"]
    bar_cols = [C_BASE, C_SFT, C_CALLM, C_CALLM, C_LORA, C_PROTO, C_OURS]

    bars = ax2.bar(conds, mh_vals, color=bar_cols, width=0.60, edgecolor="white")
    for b, cnt, col in zip(bars, mh_counts, bar_cols):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 2.5, cnt, ha="center", va="bottom",
                 fontsize=8.5, fontweight="bold" if "6/6" in cnt else "normal", color=col)

    ax2.annotate("3x Null-Space Regularization\n(ep4 Sel: 2.90x -> 4.35x)\nresolves Hyper-Connection\nresidual crosstalk!",
                 xy=(6, 98), xytext=(2.8, 81),
                 fontsize=8.2, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.35", fc="#EFF6FF", ec=C_OURS),
                 arrowprops=dict(arrowstyle="->", color=C_OURS))

    ax2.set_ylim(0, 118)
    ax2.set_ylabel("Dual-Cold SSD Multi-Hop Strict Accuracy (%)")
    ax2.set_title("(b) Qwen4-35B-A3B-FP8 Multi-Hop Causal Ablation")

    fig.tight_layout(pad=1.5)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT_DIR, f"fig4_qwen4_multihop.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_pareto_200ood()
    make_fig2_lifelong_scaling()
    make_fig3_nvme_energy()
    make_fig4_qwen4_multihop()
    print(f"Generated 4 publication figures (PNG + PDF) -> {OUT_DIR}")
