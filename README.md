<a href="#how-it-works"><img src="assets/banner.svg" width="100%" alt="LocalSleep — NVMe-Paged Continual Sleep Learning for Local Quantized MoEs"></a>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-4F46E5?style=flat-square&labelColor=0B1020" alt="MIT License"></a>
  <a href="requirements.txt"><img src="https://img.shields.io/badge/python-3.12%2B-4F46E5?style=flat-square&labelColor=0B1020&logo=python&logoColor=white" alt="Python 3.12+"></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/pytorch-ROCm%20%7C%20CUDA-4F46E5?style=flat-square&labelColor=0B1020&logo=pytorch&logoColor=white" alt="PyTorch ROCm / CUDA"></a>
  <a href="#results-gallery"><img src="https://img.shields.io/badge/models-Qwen3--8B%20%7C%20Qwen3--30B%20%7C%20Qwen4--35B--FP8-0D9488?style=flat-square&labelColor=0B1020" alt="Verified Models"></a>
  <a href="README_KO.md"><img src="https://img.shields.io/badge/docs-%ED%95%9C%EA%B5%AD%EC%96%B4%20README-0D9488?style=flat-square&labelColor=0B1020" alt="Korean README"></a>
</p>

<p align="center"><b>Teach local quantized MoEs (Qwen3-30B / Qwen4-35B-FP8) during sleep without VRAM bloat or forgetting via NVMe expert paging.</b></p>

Local LLMs Need Sleep!
LocalSleep brings Sleep-consolidated continual learning ([Behrouz et al., 2026](https://arxiv.org/abs/2606.03979)) to single-user local machines. It keeps a quantized base MoE (`Q8` or native `Block-FP8`) frozen in VRAM, consolidates new experiences into compact `15.1 MB` Q8 SwiGLU experts during offline sleep cycles, swaps low-activity experts to NVMe SSD under a strict `120 MB` hot VRAM cap, and retains only `160 KB` layer-wise Shadow Router Rows in VRAM for zero-retriever routing.

## Table of contents

- [Why LocalSleep](#why-localsleep)
- [How it works](#how-it-works)
- [Results gallery](#results-gallery)
- [Cross-architecture summary](#cross-architecture-summary)
- [Detailed benchmark tables](#detailed-benchmark-tables)
- [Quick start](#quick-start)
- [Limitations](#limitations)
- [Repository layout](#repository-layout)
- [Qwen4 Production Implementation](#qwen4-production-implementation)
- [References](#references)

---

## Why LocalSleep

Continual learning on local hardware hits three walls: in-context prompts vanish after a session, sequential SFT destroys general capabilities (dropping official MMLU from `66–70%` to `0%` on both `Qwen3-30B` and `Qwen4-35B-FP8`), and spawning a new expert per episode grows VRAM linearly ($O(N)$).

- **Bounded $O(1)$ hot VRAM, lossless cold disk.** Unlike bounded pools that overwrite evicted adapters (`CaLLM`), LocalSleep swaps cold `15.1 MB` Q8 experts to NVMe SSD while keeping hot expert VRAM strictly capped at `120 MB` (`2` slots).
- **In-model routing with zero external retriever.** Tiny `160 KB` layer-wise Shadow Router Rows (384× smaller than BF16 experts) stay in VRAM for all Hot and Cold experts, scanning 1,000 experts in `2.86 ms` (`78.2 MB` VRAM) with `0–1%` OOD false triggers.
- **Prefill-only NVMe paging, zero decode I/O.** Unlike static per-token MoE offloading (`Edge0`, `MoE-Infinity`) that triggers high SSD energy overhead, LocalSleep pages cold experts once at Prefill (`19–38 ms`) and reads `0.00 MB` from NVMe during token generation (`+1.34%` measured APU energy overhead at `L = 256`).
- **Native quantized base compatibility.** Live Wake and Sleep backprop runs directly on frozen `Weight-Only Q8` (`Qwen3-30B`, `-48.4%` VRAM) and native `Block-FP8` (`Qwen4-35B-FP8`, `-47.9%` VRAM) with no accuracy drop on official OOD benchmarks.

---

## How it works

| Stage | Mechanism |
|---|---|
| **Wake (Working Memory)** | Rapidly absorbs a new episode into a disposable SwiGLU working-memory expert (`wake_fast`) while the quantized base stays frozen. |
| **NREM Sleep (Consolidation)** | Distills `wake_fast` into a fresh Sleep Expert via On-Policy GKD + RL Learning-to-Imitate + `<0.5 ms` **FFN Null-Space Orthogonality Loss** ($\mathbb{E}_{x\in\mathcal{X}_{\text{neg}}}[\lVert S_k(x)\rVert_2^2]$). |
| **REM Sleep (Dreaming & Pruning)** | Generates mixed synthetic rollouts, filters high-gradient dreams, and resets `wake_fast` to zero so knowledge lives solely in the consolidated expert. |
| **NVMe Swap & Shadow Refresh** | Saves the expert to NVMe SSD (`15.1 MB` Q8), evicts the lowest-activity hot expert, keeps its `160 KB` Shadow Router Rows in VRAM, and runs **Retroactive Shadow Refresh** (`0` FFN weights touched). |
| **Deep-Sleep Compaction** | Offline `2 → 1` distillation merges fragmented cold SSD experts into one `15.1 MB` slot, cutting disk and router footprint by 50% while improving joint accuracy. |

```mermaid
flowchart LR
    Q["User Prompt"] --> P1["Stage 1: Prefill Shadow Scan<br/>(Frozen Q8/FP8 Base + 160 KB Shadow Rows)"]
    P1 -->|"Gate < Threshold (OOD)"| BASE["Base-Only Decode<br/>(No OOD Interference, 0 SSD I/O)"]
    P1 -->|"Hot Hit"| HOT["Hot VRAM Bank<br/>(Hard Cap = 2 Slots / 120 MB)"]
    P1 -->|"Cold Fault"| SSD["NVMe SSD Cold Pool<br/>(15.1 MB Q8 / expert, 19-38 ms)"]
    SSD -->|"1-Shot Prefetch + LRU Evict"| HOT
    HOT --> DEC["Stage 2: Zero-I/O Decode<br/>(Base + S_a + S_b, 0.00 MB Decode Read)"]
```

### Core Mathematical Formulation

Across the upper MoE layers $l \in L$ (e.g., `layers[20..39]`), each Sleep Expert $k$ consists of a cold-swappable SwiGLU FFN $S_k^{(l)}$ (`15.1 MB` Q8 total on NVMe) and a tiny VRAM-resident **Shadow Router Row** $(\mathbf{p}_k^{(l)} \in \mathbb{R}^{d}, b_k^{(l)} \in [0.05, 0.85])$ (`160 KB` FP32 total across 20 layers):

1. **Mean-Centered Shadow Gate (`Stage 1 Prefill Scan`)** — subtracts the calibrated neutral layer mean $\boldsymbol{\mu}_l$ to remove decoder anisotropy, then scores every Hot & Cold expert in one prefill pass ($\tau = 12.0$):

   $$
   \hat{\mathbf{x}}_c^{(l)} = \frac{\mathbf{x}^{(l)} - \boldsymbol{\mu}_l}{\lVert \mathbf{x}^{(l)} - \boldsymbol{\mu}_l \rVert_2}, \qquad g_k^{(l)}(\mathbf{x}) = \sigma\left(\tau \left(\hat{\mathbf{x}}_c^{(l)} \cdot \frac{\mathbf{p}_k^{(l)}}{\lVert \mathbf{p}_k^{(l)} \rVert_2} - b_k^{(l)}\right)\right)
   $$

   $$
   \mathrm{score}(k) = \frac{1}{|L|} \sum_{l \in L} \mathrm{TopKMean}_{t \in \mathrm{user}}\left(g_k^{(l)}(\mathbf{x}_t), 3\right), \qquad \mathcal{A}(q) = \mathrm{Top}_2\lbrace k \mid \mathrm{score}(k) \ge \theta_{\mathrm{gate}} \rbrace
   $$

2. **FFN Null-Space Orthogonality Loss (`NREM / REM Sleep`)** — forces $S_k^{(l)}$ to behave as an exact zero residual outside its own domain ($\lambda = 24$ on `Qwen4-35B-FP8`), preventing cross-expert interference under Hyper-Connections:

   $$
   \mathcal{L}_{\mathrm{null}}(k) = \lambda \cdot \frac{1}{|L|} \sum_{l \in L} \mathbb{E}_{\mathbf{x} \in \mathcal{X}_{\mathrm{neg}}}\left[\lVert S_k^{(l)}(\mathbf{x}) \rVert_2^2\right]
   $$

3. **Zero-I/O Additive Multi-Hop Decode (`Stage 2`)** — pages in at most 2 active experts $\mathcal{A}(q)$ once at prefill and adds them directly into the frozen MoE residual stream (`0.00 MB` NVMe reads during decode):

   $$
   \mathbf{y}^{(l)} = \mathrm{BaseMoE}^{(l)}(\mathbf{x}) + \sum_{k \in \mathcal{A}(q)} S_k^{(l)}(\mathbf{x}), \qquad |\mathcal{A}(q)| \le 2
   $$

---

## Results gallery

All benchmarks were run end-to-end on a single local workstation: AMD Strix Halo Radeon 8060S (`gfx1151`, 129.9 GB unified memory, NVMe SSD, Fedora Linux, ROCm 7.1).

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="assets/fig1_pareto_200ood.png"><img src="assets/fig1_pareto_200ood.png" width="100%" alt="Continual Accuracy vs OOD Rejection Pareto Frontier on 200 Official OOD"></a>
      <p><b>Public benchmarks &amp; 200-OOD Pareto frontier.</b> On 10 continual episodes (SQuAD + CLINC150) and 200 official OOD items, LocalSleep holds <code>78.8%</code> CLINC at <code>1.0%</code> OOD false triggers—where strict TF-IDF drops to <code>28.8%</code> and CaLLM overwrite drops to <code>42.5%</code>.</p>
    </td>
    <td width="50%" valign="top">
      <a href="assets/fig2_lifelong_scaling.png"><img src="assets/fig2_lifelong_scaling.png" width="100%" alt="24-Episode Lifelong Scaling and 1000-Expert Microbenchmark"></a>
      <p><b>O(1) VRAM scaling to 1,000 experts.</b> Hot VRAM stays flat at <code>120 MB</code> across 24 live episodes (<code>91.7%</code> SSD evicted, <code>100%</code> routing, <code>0/30</code> MMLU false triggers). At <code>N = 1,000</code>, Shadow Rows use <code>78.2 MB</code> VRAM and scan in <code>2.86 ms</code>.</p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="assets/fig3_nvme_energy.png"><img src="assets/fig3_nvme_energy.png" width="100%" alt="Hardware NVMe I/O and Strix Halo APU Energy Overhead"></a>
      <p><b>Hardware NVMe I/O &amp; APU energy audit.</b> Live <code>/proc/self/io</code> and 20 Hz <code>hwmon2</code> telemetry confirm <code>0.00 MB</code> decode-time reads, <code>+1.34%</code> energy overhead at <code>L = 256</code>, and <code>4,079×–7,342×</code> less NVMe read volume than per-token static MoE offloading.</p>
    </td>
    <td width="50%" valign="top">
      <a href="assets/fig4_qwen4_multihop.png"><img src="assets/fig4_qwen4_multihop.png" width="100%" alt="Qwen4-35B-A3B-FP8 Linear vs Indexed Attention Routing and Multi-Hop Causal Ablation"></a>
      <p><b>Qwen4-35B-FP8 hybrid attention &amp; multi-hop fix.</b> GatedDeltaNet linear-attention layers (15L) route at <code>30/30 (100%)</code> with <code>0/110</code> OOD false triggers. Stronger null-space regularization (<code>λ = 24</code>) resolves Hyper-Connection crosstalk, lifting multi-hop from <code>4/6</code> to <code>6/6 (100%)</code>.</p>
    </td>
  </tr>
</table>

---

## Cross-architecture summary

| Architecture | Base Model (Alloc) | Hot Cap | Single-Ep | Routing | Dual-Cold Multi-Hop | OOD Retention (False) | Cold NVMe Load |
|---|---|---:|---:|---:|---:|---:|---:|
| Dense (PoC) | `Qwen3-8B` (BF16, ~16 GB) | 2 / 5 | `83.3%` | Query-NLL `2.54×` | — | Gen `90.0%` (`1/10`) | `26.6 ms` |
| Pure Sparse MoE (128E) | `Qwen3-30B-A3B` (`Q8 29.6 GB`) | 2 / 5 | `96.7%` | `30/30` (`100%`) | `6/6` (`100%`) | Gen `90.0%` (`0/10`) | `19.3–31.8 ms` |
| Hybrid MoE (3:1 Linear/Indexed, Hyper-Conn, 256E, 20.5B N-gram) | `Qwen4-35B-A3B-FP8` (`FP8 55.2 GB`) | 2 / 5 | `100.0%` | `30/30` (`100%`) | `6/6` (`100%` strict) | Gen `80%` / MMLU-100 `73.0%` (`0/110`) | `32.8 ms` *(min `16.4 ms`)* |

---

## Detailed benchmark tables

Expand any section below to inspect the exact numbers backed by raw logs in [`results/`](results/).

<details>
<summary><b>W1 — Public Benchmarks + 200-Item Official OOD (Qwen3-30B-A3B, max_hot = 2 / 10)</b></summary>

Zero-test-leakage router calibration across 5 Zero-Prior `SQuAD v1.1` passages, 5 `CLINC150` domains (20 classes), 150 `MMLU` items (18 subjects), and 50 `GSM8K` items (`results/results_workshop_w1.json`, `results/results_phase2_step1.json`):

| Method (`120 MB` Hot VRAM) | SQuAD (26) | CLINC150 (80, Route) | MMLU-150 | GSM8K-50 | OOD False (/200) | Prompt Toks (SQ/CL) | Cold SSD |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base `Qwen3-30B-A3B` (BF16) | `15.4%` | `15.0%` | `79.3%` (119/150) | `86.0%` (43/50) | `0/200 (0.0%)` | `48 / 68` | — |
| Sequential Shared SFT *(Step 1)* | `30.8%` | `68.8%` | `0.0%`* | `5.0%`* | — | `48 / 68` | — |
| RAG In-Context *(Step 1)* | `84.6%` | `95.0%` | `66.7%`* | `75.0%`* | `0/50`* | `385 / 251` | — |
| `CaLLM`-Bounded (`cap=2`, No SSD, Proto) | `15.4%` | `40.0%` (`30.0%`) | `79.3%` | `86.0%` | `0/200 (0.0%)` | `48 / 68` | — |
| `CaLLM`-Bounded (`cap=2`, No SSD, Shadow) | `15.4%` | `42.5%` (`35.0%`) | `79.3%` | `86.0%` | `1/200 (0.5%)` | `48 / 68` | — |
| Raw-Prototype Cosine (Training-Free) + SSD | `50.0%` | `68.8%` (`71.2%`) | `79.3%` | `86.0%` | `0/200 (0.0%)` | `48 / 68` | `37.9 ms` |
| `LoRARetriever` (TF-IDF default `0.06`) + SSD | `50.0%` | `82.5%` (`91.2%`) | `80.0%` | `82.0%` | `116/200 (58.0%)` | `48 / 68` | `27.4 ms` |
| `LoRARetriever` (TF-IDF strict `0.33`) + SSD | `38.5%` | `28.8%` (`26.2%`) | `79.3%` | `86.0%` | `2/200 (1.0%)` | `48 / 68` | `36.8 ms` |
| **LocalSleep (BF16 Base + Q8 SSD `15.1 MB`)** | **`50.0%`** | **`78.8%`** (`85.0%`) | **`79.3%`** | **`86.0%`** | **`2/200 (1.0%)`** | **`48 / 68`** | `36.1 ms` |
| **LocalSleep (Q8 Base `29.6 GB` + Q8 SSD)** | **`50.0%`** | **`78.8%`** (`85.0%`) | **`79.3%`** | **`84.0%`** | **`2/200 (1.0%)`** | **`48 / 68`** | `30.1 ms` |

*\*Seq-SFT and RAG OOD evaluated on the 50-item split in `results/results_phase2_step1.json`.*

</details>

<details>
<summary><b>W2 — 3-Seed × 3-Order-Permutation Rigor (Qwen3-30B-A3B, Mean ± Std)</b></summary>

Full Wake → Sleep v2 → SSD Eviction (`max_hot = 2 / 5`) across Forward (`1→5`), Interleaved (`3-1-5-2-4`), and Reversed (`5→1`) arrival orders with strictly train-only threshold calibration (`results/results_workshop_w2_3seed.json`):

| Metric (`Q8 SSD 15.1 MB`, `GTT = 64.08 GB` flat) | Seed 42 (Forward) | Seed 123 (Interleaved) | Seed 777 (Reversed) | **Mean ± Std** |
|---|---:|---:|---:|---:|
| Single-Episode Accuracy (30 Qs) | `93.3%` | `86.7%` | `93.3%` | **`91.11 ± 3.85%`** |
| Shadow Top-1 Routing (Train-Only Thresh) | `93.3%` (28/30) | `93.3%` (28/30) | `93.3%` (28/30) | **`93.33 ± 0.00%`** |
| Multi-Hop Dual-Cold Routing / Accuracy | `5/6` / `5/6` | `5/6` / `4/6` | `6/6` / `4/6` | **`88.9 ± 9.6%` / `72.2 ± 9.6%`** |
| General (10) / MMLU-50 (Base `82%`) | `90.0%` / `80.0%` | `90.0%` / `80.0%` | `90.0%` / `80.0%` | **`90.0 ± 0.0%` / `80.0 ± 0.0%`** |
| OOD False Triggers (/60) | `1/60` (`1.67%`) | `1/60` (`1.67%`) | `1/60` (`1.67%`) | **`1.00 ± 0.00` (`1.67%`)** |
| FFN Null-Space Selectivity / Cold SSD | `5.15×` / `35.2 ms` | `5.31×` / `35.3 ms` | `5.08×` / `33.5 ms` | **`5.18 ± 0.12×` / `34.7 ± 1.0 ms`** |

</details>

<details>
<summary><b>W3 — Hardware NVMe I/O &amp; Strix Halo APU Energy Telemetry</b></summary>

Measured directly via Linux `/proc/self/io` and `hwmon2/power1_average` (20 Hz, 3 trials per length; `results/results_workshop_w3_nvme_energy.json`):

| Length | Mode | Time (SSD) | Avg Power | Energy (J/tok) | Total OS Read | Decode Read | Energy Delta |
|---:|---|---:|---:|---:|---:|---:|---:|
| `L = 32` | Base Only | `4.24 s` (`0 ms`) | `66.6 W` | `282.6 J` (`8.83`) | `0.29 MB` | `0.29 MB` | baseline |
| `L = 32` | Single Q8 (`15.1 MB`) | `4.37 s` (`40.6 ms`) | `66.7 W` | `291.4 J` (`9.11`) | `15.08 MB` | `0.00 MB` | `+3.1%` |
| `L = 128` | Base Only | `15.38 s` (`0 ms`) | `68.2 W` | `1,048.7 J` (`8.19`) | `0.00 MB` | `0.00 MB` | baseline |
| `L = 128` | Single Q8 (`15.1 MB`) | `15.76 s` (`25.3 ms`) | `68.0 W` | `1,072.6 J` (`8.38`) | `15.06 MB` | `0.00 MB` | `+2.3%` |
| `L = 256` | Base Only | `30.25 s` (`0 ms`) | `75.2 W` | `2,274.9 J` (`8.89`) | `0.00 MB` | `0.00 MB` | baseline |
| `L = 256` | **Single Q8 (`15.1 MB`)** | `31.02 s` (`18.4 ms`) | `74.3 W` | `2,305.3 J` (`9.01`) | **`15.06 MB`** (`60.2 KB/tok`) | **`0.00 MB`** | **`+1.34%`** |
| `L = 256` | **Multi-Hop 2-Cold (`30.1 MB`)** | `31.50 s` (`48.0 ms`) | `74.0 W` | `2,331.4 J` (`9.11`) | **`30.12 MB`** (`120.5 KB/tok`) | **`0.00 MB`** | **`+2.48%`** |

</details>

<details>
<summary><b>W4 &amp; Step 3 — Qwen4-35B-A3B-FP8 Layer Breakdown, Multi-Hop Ablation &amp; Deep-Sleep Compaction</b></summary>

- **Layer-type Shadow Routing (`layers[20..39]`, `results/results_phase2_step3_qwen4.json` &amp; `results/results_workshop_w4_qwen4.json`)**:
  - 15 GatedDeltaNet `linear_attention` layers alone: **`30/30 (100%)`** (`Diag 0.762`, `Off-Diag 0.116`, 110-OOD mean `0.142`, p95 `0.222`).
  - 5 QSA `indexed_attention` layers alone: **`30/30 (100%)`** (`Diag 0.743`, `Off-Diag 0.128`, 110-OOD mean `0.151`, p95 `0.205`).
  - Official 110-OOD (`100 MMLU across 18 subjects + 10 General`): **`73.0%` MMLU intact**, **`0 / 110 (0.00%)` false triggers**.
- **Hyper-Connection Multi-Hop Causal Ablation (`BothRouted = 6/6` in all conditions)**:
  - `A1 (λ=8, 1.0+1.0)`: `4/6` | `A2 (λ=8, 0.7+0.7)`: `4/6` | `A3 (λ=8, soft gate)`: `1/6` | `A4 (λ=8, hard top-1)`: `4/6` | **`B1 (λ=24, 1.0+1.0)`: `6/6 (100.0% strict)`** (`ep4` selectivity `2.90× → 4.35×`, Single-Ep `100%`).
- **Deep-Sleep Compaction (`Step 2`, `results/results_phase2_step2.json`)**:
  - Merging split Cold experts `aurora_p1` (#1) + `aurora_p2` (#13) into one `15.1 MB` slot (`57.2 s`): SSD/Shadow RAM `-50%`, joint accuracy **`83.3% → 100.0% (6/6)`**.

</details>

---

## Quick start

```bash
git clone https://github.com/taeyi-kim0802/LocalSleep.git
cd LocalSleep
pip install -r requirements.txt

# Point to local Hugging Face checkpoints (or HF Hub IDs)
export QWEN3_MODEL_PATH="Qwen/Qwen3-30B-A3B-Instruct-2507"
export QWEN4_MODEL_PATH="Qwen/Qwen4-35B-A3B-FP8"
export SLEEP_MOE_WORKDIR="$(pwd)"

# 1. Fetch official public benchmarks (SQuAD v1.1, CLINC150, MMLU-150, GSM8K-50)
python experiments/fetch_public_benchmarks.py
python experiments/fetch_ood_200.py

# 2. Run Qwen3-30B-A3B suite (Public benchmarks, 24-ep scaling, 3-seed, hardware energy)
python experiments/run_phase15.py
python experiments/run_phase2_step1.py
python experiments/run_phase2_step2.py
python experiments/run_workshop_w1_baselines_200ood.py
python experiments/run_workshop_w2_3seed.py
python experiments/run_workshop_w3_nvme_energy.py

# 3. Run Qwen4-35B-A3B-FP8 suite (requires transformers>=5.27.0)
python experiments/smoke_qwen4.py
python experiments/run_phase2_step3_qwen4.py
python experiments/run_workshop_w4_qwen4_multihop_fix.py

# 4. Regenerate all 4 PNG + PDF figures directly from results/*.json
python scripts/generate_figures.py
```

<details>
<summary><b>AMD ROCm Strix Halo (gfx1151) environment variables</b></summary>

```bash
export HSA_OVERRIDE_GFX_VERSION=11.5.1
export PYTORCH_ROCM_ARCH=gfx1151
export GPU_MAX_HEAP_SIZE=100
export GPU_MAX_ALLOC_PERCENT=100
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

</details>

---

## Limitations

1. **One-shot verbatim recall vs. RAG.** On Zero-Prior `SQuAD v1.1`, parametric Sleep achieves `50.0%` (matching/exceeding Behrouz et al.'s `48.9%`), whereas in-context RAG achieves `84.6%` at `3.7×–8.0×` more prompt tokens. Parametric Sleep complements—rather than replaces—verbatim RAG, excelling at zero-token-overhead skills, schemas, and recurring domain knowledge.
2. **Manual episode boundaries and belief revision.** Episodes are segmented externally in our benchmarks. Autonomous stream filtering and contradiction overriding (updating stale facts inside a Cold SSD expert) remain open work.
3. **Research PyTorch decode speed.** Our pure-PyTorch `Int8Linear` / `_dequantize_fp8_weight` wrappers and reference `GatedDeltaNet` fallbacks validate accuracy and memory fidelity on ROCm; daily-driver local serving requires fusing `15.1 MB` Q8 Sleep Experts and `160 KB` Shadow Rows into `llama.cpp`, `vLLM`, or custom HIP kernels.
4. **Compaction overlap detection.** Because Retroactive Refresh orthogonalizes discriminative router rows ($\mathbf{r}_m$), zero-I/O duplicate detection for Compaction should store a `4 KB` pre-contrastive raw domain centroid ($\mathbf{c}_m$) alongside $\mathbf{r}_m$.

---

## Repository layout

```text
LocalSleep/
├── localsleep/                        # Production Qwen4-35B-FP8 runtime, Triton/HIP kernels, daemon, Web UI
│   ├── qwen4_kernels.py               # Autograd-safe ROCm Triton FP8/GQA kernels + zero-recapture HIP Graph
│   ├── runtime.py                     # ProductionQwen4Controller (Shadow scan, thinking split, 4K rollover)
│   ├── memory_store.py                # Persistent SQLite Wake/Expert registry, chunker & Day-0 working memory
│   ├── wake_sleep_daemon.py           # Autonomous Idle/Manual Sleep v2, Belief Revision, Compaction & Archive
│   ├── server.py                      # aiohttp server (:8737) — Web Console, OpenAI /v1 API, /api/ingest, /metrics
│   └── ui/index.html                  # Real-time Console (Markdown, Thinking effort, Long-doc Ingest, Page Table)
├── src/                               # Core engine (shadow_moe, sleep engines, Qwen4 FP8 adapter, datasets)
├── experiments/                       # Reproducible benchmark runners (Phase 1.5, Step 1-3, W1-W4)
├── poc_dense_qwen3_8b/                # Initial Dense Qwen3-8B Proof-of-Concept (Paged LoRA + Query-NLL)
├── results/                           # Verified raw JSON logs backing every table & figure
├── scripts/
│   ├── serve_localsleep.py            # Production server CLI entrypoint
│   ├── verify_localsleep.py           # 7-step live E2E production verification suite
│   └── generate_figures.py            # Reproduces all 4 PNG + PDF figures from results/*.json
└── assets/                            # Banner SVG and 4 publication figures
```

---

## Qwen4 Production Implementation

Beyond the research benchmarks above, [`localsleep/`](localsleep/) packages **Qwen4-35B-A3B-FP8** into a single-machine daily-driver serving runtime with real-time Triton/HIP decoding, autonomous Wake–Sleep consolidation, an OpenAI-compatible API, an interactive Web Console, and **fixed-4K KV ultra-long context handling** via Sleep memory.

### Architecture & Key Capabilities

| Component | Implementation |
|---|---|
| **Fast ROCm Decode Engine** ([`qwen4_kernels.py`](localsleep/qwen4_kernels.py)) | Autograd-safe Triton Block-FP8 MoE + 2-stage **Sparse GQA Flash-Decoding** + pre-allocated dual Sleep slots controlled by a GPU `slot_scales` tensor (`Base-Only ↔ 1 Expert ↔ 2 Experts` with **zero HIP `CUDAGraph` recapture**). Sustains `15.2–16.0 tok/s` at `57.6 GB` GTT (`ctx=4096`). |
| **Autonomous Wake–Sleep Daemon** ([`wake_sleep_daemon.py`](localsleep/wake_sleep_daemon.py)) | Value-gated Wake capture (`Query-NLL` surprise + explicit memory cues), immediate Day-0 working-memory bridge prior to sleep, background idle/manual **Sleep v2** (`λ = 24`), **Belief Revision** (`POST /api/experts/{eid}/revise`), **2→1 Deep-Sleep Compaction**, and zero-deletion **Forget** (moves `.safetensors` to `_archive/`). |
| **Fixed-4K Ultra-Long Context** ([`runtime.py`](localsleep/runtime.py), [`memory_store.py`](localsleep/memory_store.py)) | Keeps `StaticCache(max_cache_len=4096)` and HIP Graph untouched while supporting arbitrarily long inputs via: **(1) Chunked Document/File Ingest (`POST /api/ingest`)** splitting long text/files into natural `~2,200`-char overlapping chunks with sibling-aware Shadow Router refresh; and **(2) Automatic 4K Conversation Rollover** archiving evicted oldest turns into `wake_episodes` (`sha1`-deduplicated) for immediate Day-0 recall and offline Sleep consolidation. |
| **Thinking Control & Web Console** ([`server.py`](localsleep/server.py), [`ui/index.html`](localsleep/ui/index.html)) | Supports Qwen4 `reasoning_effort` (`off` / `low` / `high` / `xhigh`), exact `</think>` token-ID stream separation (`reasoning_content` vs. `content`), up to `3584` output tokens (default `2048`), XSS-safe Markdown + collapsible `<details>` thinking UI, OpenAI `/v1/chat/completions`, and Prometheus `/metrics`. |

### Live Production Verification (AMD Strix Halo `gfx1151`, `ctx=4096`)

| Verification Check | Observed Result |
|---|---|
| **Decode & Markdown Completion** (`off` / `low` / `high`, `max_tokens=2048`) | `15.98 tok/s`, exact `</think>` split (`reasoning_content` vs. `content`), `finish_reason=stop` with intact tables & fenced code blocks |
| **7-Step Service E2E** ([`scripts/verify_localsleep.py`](scripts/verify_localsleep.py)) | `7/7 PASS` — Day-0 pre-sleep recall → Sleep v2 (`15.1 MB` Q8, `Sel=5.10×`) → Shadow recall (`0.9368`) → Belief Revision (`Sel=4.50×`) → Clean `_archive/` forget |
| **4K Conversation Overflow Rollover** | Multi-turn history exceeding `4K` rolled `8` oldest turns into Wake buffer (`prompt_tokens=2998 < 4096`), immediately recalled Turn-1 facts on the same turn, `0` duplicates on repeat turns |
| **Chunked Long-Doc Ingest → Cold NVMe Recall** | `6,428`-char spec (`4` chunks) recalled immediately via Day-0 before Sleep; after Sleep consolidation (`day0=0`), Cold NVMe swap (`37.96 ms`, `15.15 tok/s`) recalled Part 4 (`score=0.7423 > gate=0.386`) while keeping OOD at `0.057–0.097` (`base_ood`, `0` faults) |

### Running the Production Server

```bash
# 1. Start the LocalSleep server (:8737) with Web Console + OpenAI /v1 API
python scripts/serve_localsleep.py \
  --model-path "${QWEN4_MODEL_PATH:-Qwen/Qwen4-35B-A3B-FP8}" \
  --state-dir ./localsleep_state \
  --port 8737 \
  --max-cache-len 4096 \
  --max-hot-experts 2 \
  --idle-minutes 15

# 2. Open the interactive Web Console
#    http://127.0.0.1:8737/

# 3. Run the 7-step live E2E verification suite
python scripts/verify_localsleep.py --base-url http://127.0.0.1:8737
```

---

## References

- Behrouz et al., *Language Models Need Sleep: Learning to Self-Modify and Consolidate Memories* ([arXiv:2606.03979](https://arxiv.org/abs/2606.03979), 2026)
- Lee et al., *Do Language Models Need Sleep? Offline Recurrence for Improved Online Inference* (NeurIPS 2026)
- Celik et al., *CaLLM: Continual Adaptation of LLMs via Non-Parametric Adapter Routing* (`arXiv:2610.36994`, CoLLAs 2026)
- Abu Ayyash, *Brainstacks: Frozen MoE-LoRA Stacks with Null-Space Projection* (`arXiv:2604.01152`, 2026)
- Lin et al., *Edge0: Serving 35B MoEs from SSD with Trained Routing Prediction* (`arXiv:2609.18063`, 2026)
- SNU, *SSD Offloading for LLM Mixture-of-Experts Weights Considered Harmful in Energy Efficiency* (IEEE CAL, 2025)
- Zhao et al., *LoRARetriever* (2024); Ostapenko et al., *Arrow* (`arXiv:2405.11157`, 2024)
