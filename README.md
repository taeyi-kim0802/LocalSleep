# LocalSleep

**Give your local quantized LLM lifelong memory — learn while it sleeps, swap cold experts (`15 MB` Q8) to NVMe SSD, and keep VRAM strictly flat.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12+-3776AB.svg)](https://www.python.org/)
[![PyTorch ROCm / CUDA](https://img.shields.io/badge/PyTorch-2.13%20ROCm%2FCUDA-EE4C2C.svg)](https://pytorch.org/)
[![Local Hardware](https://img.shields.io/badge/Tested%20on-Strix%20Halo%20128GB%20%2B%20NVMe-1D4ED8.svg)](#1-cross-architecture-overview)
[![Models](https://img.shields.io/badge/Models-Qwen3--8B%20%7C%20Qwen3--30B--A3B%20%7C%20Qwen4--35B--A3B--FP8-0D9488.svg)](#1-cross-architecture-overview)

> **[한국어 요약 (Korean README)](README_KO.md)**

**LocalSleep** (*Shadow-Row Native MoE Sleep with NVMe Virtual Memory*) solves the unbounded $O(N)$ VRAM growth of Sleep-consolidated continual learning ([Behrouz et al., 2026](https://arxiv.org/abs/2606.03979)) on **single-user local quantized hardware**.

Instead of keeping all continually consolidated experts resident in GPU memory (unbounded VRAM), overwriting old slots when a bounded pool fills (`CaLLM`), or paging static base experts on every decode token (`Edge0` / `MoE-Infinity`, which triggers ~12× SSD energy spikes per [SNU, IEEE CAL 2025]), our system:

1. **Keeps the quantized Base MoE 100% resident in VRAM** (`Weight-Only INT8 Q8` or `Native Block-FP8`) while evicting low-activity consolidated **Sleep Experts (`15.1 MB` Q8)** to **NVMe SSD** under a strict **$O(1)$ Hot VRAM cap (`120 MB` = 2 slots)**.
2. **Keeps ultra-compact layer-wise Shadow Router Rows (`160 KB/expert`, 384× smaller than BF16 experts) resident in VRAM** for *all* Hot and Cold SSD experts—enabling a **single-pass Prefill Shadow Scan** across 1,000 Cold SSD experts in **`2.86 ms`** (`78.2 MB` VRAM) with **zero external retriever**.
3. **Executes 1-shot Prefill-time NVMe paging (`19–38 ms`) with `0.00 MB` decode-time SSD I/O**, reducing NVMe read volume by **`4,079×–7,342×`** vs. per-token static MoE offloading and keeping real measured APU energy overhead to **`+1.34%`** at `L = 256` tokens.
4. **Enforces Dual-Level Orthogonality**: (i) Contrastive Negative Gate Suppression + **Automatic Retroactive Shadow-Row Refresh** (`0` FFN weights touched) to eliminate asymmetric router drift, and (ii) **Decoupled FFN Null-Space Orthogonality Loss** ($\mathbb{E}_{x\in\mathcal{X}_{\text{neg}}}[\|S_k(x)\|_2^2]$, `<0.5 ms/step`) for interference-free Multi-Hop Dual-Cold expert composition and OOD safety.
5. **Compacts redundant Cold SSD experts (`2 → 1`) offline via Deep-Sleep Compaction** (`50%` SSD & Shadow-RAM reduction with improved joint accuracy).

```mermaid
flowchart LR
    Q["User Prompt"] --> P1["Stage 1: Prefill Shadow Scan<br/>(Frozen Quantized Base + VRAM Shadow Rows, 160 KB/expert)"]
    P1 -->|"Gate < Threshold (OOD)"| BASE["Base-Only Decode<br/>(0% OOD Interference, 0 SSD I/O)"]
    P1 -->|"Gate >= Threshold (Hot Hit)"| HOT["Hot VRAM Sleep Bank<br/>(Strict Cap = 2 Slots / 120 MB)"]
    P1 -->|"Gate >= Threshold (Cold Fault)"| SSD["NVMe SSD Cold Pool<br/>(15.1 MB Q8 / expert, 19-38 ms)"]
    SSD -->|"1-Shot Prefill Prefetch + LRU Evict"| HOT
    HOT --> DEC["Stage 2: Zero-I/O Autoregressive Decode<br/>(Base + S_a + S_b, 0.00 MB Decode NVMe Read)"]
```

---

## 1. Cross-Architecture Overview

All experiments were executed end-to-end on a **single consumer/workstation APU**: AMD Strix Halo Radeon 8060S (`gfx1151`, 129.9 GB unified memory, NVMe SSD, Fedora Linux, ROCm 7.1).

| Architecture Paradigm | Base Model (Precision / Alloc) | Hot Cap | Single-Ep Acc | Shadow Routing | Dual-Cold Multi-Hop | OOD Retention (False Triggers) | Cold NVMe Load (`posix_fadvise`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Dense Transformer** (PoC) | `Qwen3-8B` (BF16 / ~16 GB) | 2 / 5 | `83.3%` *(Base `0%`, SFT `36.7%`)* | Query-NLL `2.54×` sep. | — | Gen `90.0%` (`1/10`) | `26.6 ms` (LoRA) |
| **Pure Sparse MoE** (128E, Top-8, GQA) | `Qwen3-30B-A3B` (BF16 `57.6 GB` / **Q8 `29.6 GB`**) | 2 / 5 | **`96.7%`** *(Base `0%`, SFT `20.0%`)* | **`30/30` (`100%`)** | **`6/6` (`100%`)** *(actual)* | Gen `90.0%` (**`0/10`**) | `19.3–31.8 ms` (`15.1 MB` Q8) |
| **Next-Gen Hybrid MoE** (3:1 GatedDeltaNet Linear + QSA Indexed Attn, Hyper-Connections, 256E + Shared, 20.5B N-gram `ple`) | **`Qwen4-35B-A3B-FP8`** (**Native Block-FP8 `55.2 GB`** vs BF16 `105.9 GB`) | 2 / 5 | **`100.0%`** *(Base `0%`, SFT `23.3%`)* | **`30/30` (`100%`)** | **`6/6` (`100%` strict)** *(HC `λ=24`)* | Gen `80.0%` / **MMLU-100 `73.0%`** (**`0/110`**) | **`32.8 ms`** *(min `16.4 ms`, `15.1 MB` Q8)* |

---

## 2. Key Experimental Results

### 2.1 Public Benchmarks & 200-Item OOD Pareto Frontier (`W1` + `Step 1`, `Qwen3-30B-A3B`)

10 continual episodes (**5 Zero-Prior `SQuAD v1.1`** passages + **5 `CLINC150`** domains / 20 intents) under strict `max_hot = 2 / 10` (**80% SSD eviction**), evaluated on **200 Official OOD items** (**150 `MMLU` across 18 subjects + 50 `GSM8K`**) with strictly zero-test-leakage threshold calibration.

![Continual Accuracy vs OOD Pareto Frontier](assets/fig1_pareto_200ood.png)

| Method (`max_hot = 2 / 10`, `120 MB` Hot VRAM) | SQuAD (26) | CLINC150 (80, Route) | MMLU-150 (18 subj) | GSM8K-50 | **OOD False (/200)** | Prompt Toks (SQ/CL) | Cold SSD |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base `Qwen3-30B-A3B` (BF16) | `15.4%` | `15.0%` | `79.3%` (119/150) | `86.0%` (43/50) | `0/200 (0.0%)` | `48 / 68` | — |
| Sequential Shared SwiGLU SFT *(Step 1)* | `30.8%` | `68.8%` | **`0.0%`*** | **`5.0%`*** | — | `48 / 68` | — |
| RAG In-Context *(Step 1)* | `84.6%` | `95.0%` | `66.7%`* | `75.0%`* | `0/50`* | **`385 / 251`** (3.7–8×) | — |
| `CaLLM`-Bounded Overwrite (`cap=2`, No SSD, Proto) | `15.4%` | `40.0%` (`30.0%`) | `79.3%` | `86.0%` | `0/200 (0.0%)` | `48 / 68` | — |
| `CaLLM`-Bounded Overwrite (`cap=2`, No SSD, Shadow) | `15.4%` | `42.5%` (`35.0%`) | `79.3%` | `86.0%` | `1/200 (0.5%)` | `48 / 68` | — |
| Training-Free Raw-Prototype Cosine + Q8 SSD | `50.0%` | `68.8%` (`71.2%`) | `79.3%` | `86.0%` | `0/200 (0.0%)` | `48 / 68` | `37.9 ms` |
| `LoRARetriever` (TF-IDF default `0.06`) + Q8 SSD | `50.0%` | `82.5%` (`91.2%`) | `80.0%` | `82.0%` | **`116/200 (58.0%)`** | `48 / 68` | `27.4 ms` |
| `LoRARetriever` (TF-IDF strict calib `0.33`) + Q8 SSD | **`38.5%`** | **`28.8%`** (`26.2%`) | `79.3%` | `86.0%` | `2/200 (1.0%)` | `48 / 68` | `36.8 ms` |
| **Ours: Sleep v2 (BF16 Base + Q8 SSD `15.1 MB`)** | **`50.0%`** | **`78.8%`** (`85.0%`) | **`79.3%`** *(0%p)* | **`86.0%`** *(0%p)* | **`2/200 (1.0%)`** | **`48 / 68`** | `36.1 ms` |
| **Ours: Sleep v2 (Q8 Base `29.6 GB` + Q8 SSD)** | **`50.0%`** | **`78.8%`** (`85.0%`) | **`79.3%`** *(119/150)* | **`84.0%`** *(42/50)* | **`2/200 (1.0%)`** | **`48 / 68`** | `30.1 ms` |

*\*Seq-SFT and RAG OOD evaluated on the 50-item split in `results/results_phase2_step1.json`; all W1 methods evaluated on the full 200-item OOD split in `results/results_workshop_w1.json`.*

---

### 2.2 3-Seed × 3-Permutation Order-Invariance Rigor (`W2`, `Qwen3-30B-A3B`)

Full Wake → Sleep v2 → SSD Eviction (`max_hot = 2 / 5`) across 3 seeds and 3 arrival permutations (**Forward `1→5`**, **Interleaved `3-1-5-2-4`**, **Reversed `5→1`**), strictly zero-test-leakage calibrated (`results/results_workshop_w2_3seed.json`):

| Metric (`Q8 SSD 15.1 MB`, `GTT = 64.08 GB` flat) | Seed 42 (Forward) | Seed 123 (Interleaved) | Seed 777 (Reversed) | **Mean ± Std** |
|---|---:|---:|---:|---:|
| Single-Episode Accuracy (30 Qs) | `93.3%` | `86.7%` | `93.3%` | **`91.11 ± 3.85%`** |
| Shadow Top-1 Routing (Train-Only Thresh) | `93.3%` (28/30) | `93.3%` (28/30) | `93.3%` (28/30) | **`93.33 ± 0.00%`** |
| Multi-Hop Dual-Cold Routing / Accuracy | `5/6` / `5/6` | `5/6` / `4/6` | `6/6` / `4/6` | **`88.9 ± 9.6%` / `72.2 ± 9.6%`** |
| General (10) / Official MMLU-50 (Base `82%`) | `90.0%` / `80.0%` | `90.0%` / `80.0%` | `90.0%` / `80.0%` | **`90.0 ± 0.0%` / `80.0 ± 0.0%`** |
| OOD False Triggers (/60) | `1/60` (`1.67%`) | `1/60` (`1.67%`) | `1/60` (`1.67%`) | **`1.00 ± 0.00` (`1.67%`)** |
| FFN Null-Space Selectivity (`pos/neg rms`) | `5.15×` | `5.31×` | `5.08×` | **`5.18 ± 0.12×`** |
| Cold NVMe SSD Load Latency | `35.2 ms` | `35.3 ms` | `33.5 ms` | **`34.67 ± 1.04 ms`** |

---

### 2.3 Lifelong Scaling (24 Episodes & 1,000 Experts) + Deep-Sleep Compaction (`Step 2`)

![24-Episode Lifelong Scaling and 1000-Expert Microbenchmark](assets/fig2_lifelong_scaling.png)

- **24-Episode Continuous Stream (`max_hot = 2`, 91.7% SSD evicted)**: Hot VRAM strictly **`120.0 MB`** at every checkpoint (`N = 4..24`), **Shadow Routing = `100.0%` (`24/24`)**, final 30-Q MMLU OOD false triggers = **`0/30` (`66.7%` intact)**.
- **1,000-Expert Vectorized Shadow Scan**: **`78.16 MB` VRAM** (384× smaller than `30 GB` naive BF16 experts), **`2.86 ms`** 20-layer scan latency, `14.74 GB` Q8 SSD pool.
- **Deep-Sleep Compaction (`2 → 1` Cold SSD Merging)**: Merging split Cold episodes (`aurora_p1` @ #1 + `aurora_p2` @ #13) cuts SSD/Shadow footprint by **50%** (`30.2 → 15.1 MB`) while boosting joint accuracy from **`83.3% → 100.0% (6/6)`** in `57.2 s`.

---

### 2.4 Real Hardware NVMe I/O & Strix Halo APU Energy Audit (`W3`)

Directly measured via Linux kernel `/proc/self/io` (`read_bytes`) and AMD Strix Halo `hwmon2/power1_average` (20 Hz sampling, 3 trials per length; `results/results_workshop_w3_nvme_energy.json`):

![Live Hardware Energy Overhead and NVMe Read Volume](assets/fig3_nvme_energy.png)

- **Decode-time NVMe read volume**: Strictly **`0.00 MB`** across `L ∈ {32, 128, 256}` tokens.
- **Amortized APU Energy Overhead**: **`+3.1%` (`L=32`) → `+2.3%` (`L=128`) → `+1.34%` (`L=256`, Single Q8 `15.06 MB`)** and **`+2.48%` (`L=256`, Dual-Cold Multi-Hop `30.12 MB`)**.
- **Comparison vs. Static Per-Token Base MoE SSD Offloading** (e.g., `Edge0` / `MoE-Infinity` / SNU `IEEE CAL 2025` 12× energy warning): Even assuming an optimistic 75% RAM cache hit rate (`432 MB/tok` on Qwen3, `240 MB/tok` on Qwen4), our Prefill-1-Shot continual paging reads **`4,079×` (`Qwen4`) to `7,342×` (`Qwen3`) less NVMe data** per 256-token response.

---

### 2.5 Next-Gen Architecture Port: `Qwen4-35B-A3B-FP8` (`Step 3` + `W4`)

Ported with zero structural modification onto `Qwen/Qwen4-35B-A3B-FP8` (40 layers: **30 GatedDeltaNet Linear-Attn + 10 QSA Indexed Full-Attn**, **Multi-Stream Hyper-Connections**, **256 FP8 Experts + Shared Expert**, **20.5B FP8 Hashed N-gram `ple` table**; `TorchAlloc = 55.18 GB` vs `105.9 GB` BF16 = **`-47.9%` VRAM**):

![Qwen4 Linear vs Indexed Attention Routing and Multi-Hop Causal Ablation](assets/fig4_qwen4_multihop.png)

- **Linear-Attention Routing Discovery**: Even the **15 GatedDeltaNet `linear_attention` layers alone** achieve **`30/30 (100.0%)` Top-1 routing** (`Diag 0.762`, `Off-Diag 0.116`, slightly sharper than the 5 `indexed_attention` layers `0.743 / 0.128`) and **`0 / 110 (0.00%)` OOD false triggers** across **100 Official MMLU (18 subjects, `73.0%` intact) + 10 General**!
- **Hyper-Connection Multi-Hop Causal Fix (`4/6 → 6/6` Strict `100%`)**: While Seq-SFT collapses Qwen4 Official MMLU (`70.0% → 0.0%`), naive decode damping (`0.7×`) stays at `4/6` and soft gating (`shadow_active`) drops to `1/6` due to decoupled scale mismatch; **3× stronger training-time FFN Null-Space Regularization (`λ_null = 24.0`)** counteracts Hyper-Connection residual amplification (`ep4` selectivity `2.90× → 4.35×`), lifting Dual-Cold Multi-Hop to **`6/6 (100.0% strict)`** while keeping Single-Ep at **`100.0%` (30/30)**!

---

## 3. Repository Structure

```text
LocalSleep/
├── src/                               # Core reusable library
│   ├── shadow_moe.py                  # ShadowSleepMoEBlock, ShadowRouterRow, OS NVMe Paging, Int8 Q8 Base
│   ├── moe_sleep_engine.py            # Wake/Sleep Stage 1 (GKD + LTI + Contrastive Gate + REM Dreaming)
│   ├── moe_sleep_engine_v2.py         # Sleep v2: Decoupled Routing-Execution + FFN Null-Space + Retroactive Refresh
│   ├── qwen4_adapter.py               # Qwen4-35B-A3B-FP8 ROCm Pure-PyTorch Block-FP8 Patch & Hybrid Controller
│   ├── moe_dataset.py                 # Private continual episodes, Multi-Hop Qs, General & Neutral buffers
│   └── moe_dataset_v2.py              # Full-sentence Wake QA dataset
├── experiments/                       # End-to-end reproducible experiment scripts
│   ├── fetch_public_benchmarks.py     # Official SQuAD v1.1, CLINC150, MMLU, GSM8K downloader
│   ├── fetch_ood_200.py               # Expanded 200-item OOD (150 MMLU across 18 subjects + 50 GSM8K)
│   ├── run_phase15.py                 # Phase 1.5 Qwen3-30B-A3B BF16 & Q8 Base benchmark
│   ├── run_phase2_step1.py            # Step 1: 6-Method Public Benchmarks (vs RAG, LoRARetriever, Seq-SFT)
│   ├── run_phase2_step2.py            # Step 2: 24-Ep Scaling + 1,000-Expert Microbenchmark + Compaction
│   ├── run_phase2_step3_qwen4.py      # Step 3: Qwen4-35B-A3B-FP8 Native FP8 Live Sleep & Layer Breakdown
│   ├── run_workshop_w1_baselines_200ood.py   # W1: 200-OOD + CaLLM-Bounded + Raw-Prototype + Strict LoRARetriever
│   ├── run_workshop_w2_3seed.py       # W2: 3-Seed x 3-Order-Permutation Rigor (Mean +/- Std)
│   ├── run_workshop_w3_nvme_energy.py # W3: Hardware /proc/self/io & AMD hwmon2 APU Power/Energy Audit
│   ├── run_workshop_w4_qwen4_multihop_fix.py # W4: Qwen4 110-OOD + Multi-Hop Hyper-Connection Causal Fix
│   └── smoke_qwen4.py                 # 1-minute Qwen4-35B-A3B-FP8 ROCm smoke test
├── poc_dense_qwen3_8b/                # Initial Dense Qwen3-8B Proof-of-Concept (Paged LoRA + Query-NLL)
├── results/                           # Verified raw JSON logs for every table & figure
├── scripts/generate_figures.py        # Reproduces all 4 PNG + PDF figures directly from results/*.json
├── assets/                            # Generated 300-DPI PNG & vector PDF figures
├── requirements.txt
└── LICENSE
```

---

## 4. Quickstart & Reproduction

### Environment Setup

```bash
git clone https://github.com/taeyi-kim0802/LocalSleep.git
cd LocalSleep
pip install -r requirements.txt
# Optional: point to local Hugging Face model directories & working directory
export QWEN3_MODEL_PATH="Qwen/Qwen3-30B-A3B-Instruct-2507"
export QWEN4_MODEL_PATH="Qwen/Qwen4-35B-A3B-FP8"
export SLEEP_MOE_WORKDIR="$(pwd)"
```

*(For AMD ROCm Strix Halo `gfx1151`, set `HSA_OVERRIDE_GFX_VERSION=11.5.1 PYTORCH_ROCM_ARCH=gfx1151 GPU_MAX_HEAP_SIZE=100 GPU_MAX_ALLOC_PERCENT=100 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.)*

### Running the Benchmarks

```bash
# 1. Fetch official public datasets (SQuAD v1.1, CLINC150, MMLU-150, GSM8K-50)
python experiments/fetch_public_benchmarks.py
python experiments/fetch_ood_200.py

# 2. Core Qwen3-30B-A3B benchmarks (Step 1, Step 2, W1, W2, W3)
python experiments/run_phase15.py
python experiments/run_phase2_step1.py
python experiments/run_phase2_step2.py
python experiments/run_workshop_w1_baselines_200ood.py
python experiments/run_workshop_w2_3seed.py
python experiments/run_workshop_w3_nvme_energy.py

# 3. Qwen4-35B-A3B-FP8 port & Multi-Hop causal ablation (requires transformers>=5.27.0)
python experiments/smoke_qwen4.py
python experiments/run_phase2_step3_qwen4.py
python experiments/run_workshop_w4_qwen4_multihop_fix.py

# 4. Regenerate all 4 figures directly from results/*.json
python scripts/generate_figures.py
```

---

## 5. Honest Limitations & Future Work

In keeping with strict empirical reporting, we highlight four explicit boundaries of our current prototype:

1. **One-Shot Verbatim Document Recall vs. RAG**: On Zero-Prior `SQuAD v1.1`, parametric Sleep consolidation achieves `50.0%` (reproducing/exceeding Behrouz et al.'s `48.9%`), whereas in-context RAG achieves `84.6%` at the cost of `3.7×–8.0×` more prompt tokens. Parametric Sleep is best positioned as a **zero-token-overhead long-term memory for persistent skills, schemas, and recurring domain knowledge** complementing—not replacing—verbatim RAG.
2. **Manual Episode Boundaries & Belief Revision**: Episodes are segmented externally in our benchmarks. Autonomous stream segmentation, hallucination filtering, and contradiction overriding (updating an existing Cold SSD expert's facts) remain important next steps.
3. **Pure-PyTorch Quantized Execution Overhead**: Our weight-only `Int8Linear` / `_dequantize_fp8_weight` wrappers and reference PyTorch `GatedDeltaNet` fallbacks prove algorithmic and memory fidelity (`0.0%p` loss) on ROCm, but production local serving requires fusing our `15.1 MB` Q8 Sleep Experts and `160 KB` Shadow Rows into a fast inference runtime (`llama.cpp` / `vLLM` / custom HIP kernels).
4. **Compaction Overlap Detection**: Because Retroactive Refresh orthogonalizes discriminative router rows ($\mathbf{r}_m$), zero-I/O overlap detection for Deep-Sleep Compaction should store pre-contrastive raw domain centroids ($\mathbf{c}_m$, `4 KB`) alongside $\mathbf{r}_m$.

---

## 6. Key Related Work

- **Sleep-Inspired Continual Learning**: Behrouz et al., *Language Models Need Sleep: Learning to Self-Modify and Consolidate Memories* (`arXiv:2606.03979`, 2026); Lee et al., *Do Language Models Need Sleep? Offline Recurrence for Improved Online Inference* (NeurIPS 2026).
- **Bounded Adapter Pools & Modular CL**: Celik et al., *CaLLM: Continual Adaptation of LLMs via Non-Parametric Adapter Routing* (`arXiv:2610.36994`, CoLLAs 2026); Abu Ayyash, *Brainstacks: Frozen MoE-LoRA Stacks with Null-Space Projection* (`arXiv:2604.01152`, 2026); Zhao et al., *LoRARetriever* (2024); Ostapenko et al., *Arrow* (`arXiv:2405.11157`, 2024).
- **Static MoE SSD Offloading & Energy Analysis**: Lin et al., *Edge0: Serving 35B MoEs from SSD with Trained Routing Prediction* (`arXiv:2609.18063`, 2026); SNU, *SSD Offloading for LLM Mixture-of-Experts Weights Considered Harmful in Energy Efficiency* (IEEE CAL, 2025).
