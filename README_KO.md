<a href="#작동-방식"><img src="assets/banner.svg" width="100%" alt="LocalSleep — 로컬 양자화 MoE를 위한 NVMe 기반 수면 지속 학습"></a>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-4F46E5?style=flat-square&labelColor=0B1020" alt="MIT License"></a>
  <a href="requirements.txt"><img src="https://img.shields.io/badge/python-3.12%2B-4F46E5?style=flat-square&labelColor=0B1020&logo=python&logoColor=white" alt="Python 3.12+"></a>
  <a href="#빠른-실행"><img src="https://img.shields.io/badge/pytorch-ROCm%20%7C%20CUDA-4F46E5?style=flat-square&labelColor=0B1020&logo=pytorch&logoColor=white" alt="PyTorch ROCm / CUDA"></a>
  <a href="#실험-결과-갤러리"><img src="https://img.shields.io/badge/models-Qwen3--8B%20%7C%20Qwen3--30B%20%7C%20Qwen4--35B--FP8-0D9488?style=flat-square&labelColor=0B1020" alt="Verified Models"></a>
  <a href="README.md"><img src="https://img.shields.io/badge/docs-English%20README-0D9488?style=flat-square&labelColor=0B1020" alt="English README"></a>
</p>

<p align="center"><b>VRAM 증가나 기존 성능 손실 없이, NVMe 전문가 페이징으로 로컬 양자화 MoE(Qwen3-30B / Qwen4-35B-FP8)를 수면 학습합니다.</b></p>

LocalSleep은 Google의 [*Language Models Need Sleep*](https://arxiv.org/abs/2606.03979) 수면 지속 학습을 단일 로컬 머신에서 동작하도록 재설계한 프로젝트입니다. 양자화 베이스 MoE(`Q8` / 네이티브 `Block-FP8`)를 VRAM에 동결해 두고, 새 지식은 수면 단계에서 `15.1 MB` Q8 SwiGLU 전문가로 통합한 뒤, 안 쓰는 전문가는 NVMe SSD로 축출하고 VRAM에는 `160 KB`짜리 Shadow Router Row만 남겨 외부 검색기 없이도 콜드 기억을 호출합니다.

## 목차

- [배경 및 핵심 설계](#배경-및-핵심-설계)
- [작동 방식](#작동-방식)
- [실험 결과 갤러리](#실험-결과-갤러리)
- [아키텍처 교차 요약](#아키텍처-교차-요약)
- [상세 실험 수치](#상세-실험-수치)
- [빠른 실행](#빠른-실행)
- [한계점 및 향후 과제](#한계점-및-향후-과제)
- [Qwen4 실전 구현](#qwen4-실전-구현)

---

## 배경 및 핵심 설계

로컬 LLM에 새 지식을 계속 학습시키려 할 때 마주치는 세 가지 문제를 OS 가상 메모리 관점으로 해결했습니다. (순차 SFT 시 `Qwen3-30B`·`Qwen4-35B-FP8` 모두 공식 MMLU가 `66–70%`에서 `0%`로 붕괴하고, 에피소드마다 전문가를 VRAM에 쌓으면 $O(N)$으로 메모리가 폭발합니다.)

- **Hot VRAM `120 MB` 고정, Cold 기억은 NVMe SSD 무손실 보관.** 용량이 차면 옛 어댑터를 덮어쓰는 방식(`CaLLM`)과 달리, 사용 빈도가 낮은 `15.1 MB` Q8 전문가를 SSD로 축출해 과거 기억을 잃지 않으면서 VRAM을 상수로 유지합니다.
- **외부 검색기 없는 모델 내부 라우팅.** 상위 20개 레이어의 경량 Shadow Router Row(`160 KB / 전문가`, BF16 전문가 대비 384배 압축)만 VRAM에 남겨, 1,000개 전문가도 `2.86 ms` (`78.2 MB`) 만에 스캔하며 OOD 오작동을 `0~1%`로 억제합니다.
- **Prefill 1회 페이징 / 디코드 I/O `0.00 MB`.** 매 토큰 정적 MoE 가중치를 SSD에서 읽는 오프로딩(`Edge0` 등)과 달리, Prefill 시점에 필요한 전문가만 한 번 불러와(`19~38 ms`) `L = 256` 기준 실측 APU 에너지 증가를 `+1.34%`로 줄였습니다.
- **로컬 양자화 베이스 직접 학습.** 동결된 `Weight-Only Q8` (`Qwen3-30B`, `-48.4%` VRAM)과 네이티브 `Block-FP8` (`Qwen4-35B-FP8`, `-47.9%` VRAM) 위에서 실시간 Wake–Sleep 역전파가 기존 성능 손실 없이 동작합니다.

---

## 작동 방식

| 단계 | 동작 내용 |
|---|---|
| **Wake (단기 작업 기억)** | 베이스 모델은 동결한 채 일회용 SwiGLU 작업 기억(`wake_fast`)에 새 에피소드를 빠르게 흡수합니다. |
| **NREM Sleep (기억 통합)** | `wake_fast`를 교사로 삼아 On-Policy GKD + RL 모방학습 + `<0.5 ms` **FFN Null-Space 직교성 손실**로 새 Sleep 전문가를 증류합니다. |
| **REM Sleep (꿈꾸기 & 가지치기)** | 혼합 합성 데이터로 보강한 뒤 `wake_fast`를 0으로 초기화해 지식이 온전히 장기 전문가로 전이되었는지 검증합니다. |
| **NVMe 스왑 & 소급 리프레시** | 전문가를 NVMe SSD(`15.1 MB` Q8)에 저장하고 가장 덜 쓰인 Hot 전문가를 축출한 뒤, FFN은 건드리지 않고 `160 KB` Shadow Row만 대칭 재정렬합니다. |
| **Deep-Sleep Compaction** | 쪼개진 Cold SSD 전문가 2개를 오프라인 `2 → 1` 증류로 1슬롯(`15.1 MB`)에 병합해 용량을 50% 줄입니다. |

### 핵심 작동 수식

상위 MoE 레이어 $l \in L$ (`layers[20..39]`)에서 각 Sleep 전문가 $k$는 NVMe로 스왑되는 SwiGLU FFN $S_k^{(l)}$(`15.1 MB` Q8)과 VRAM에 상시 상주하는 **Shadow Router Row** $(\mathbf{p}_k^{(l)} \in \mathbb{R}^{d}, b_k^{(l)} \in [0.05, 0.85])$(`160 KB`)로 구성됩니다.

1. **mean shadow gate (`Stage 1 Prefill 스캔`)** — 일반 텍스트 평균 $\boldsymbol{\mu}_l$을 빼 디코더 이방성(anisotropy)을 제거한 뒤, 단 1회 Prefill로 모든 Hot/Cold 전문가를 채점합니다 ($\tau = 12.0$):

   $$
   \hat{\mathbf{x}}_c^{(l)} = \frac{\mathbf{x}^{(l)} - \boldsymbol{\mu}_l}{\lVert \mathbf{x}^{(l)} - \boldsymbol{\mu}_l \rVert_2}, \qquad g_k^{(l)}(\mathbf{x}) = \sigma\left(\tau \left(\hat{\mathbf{x}}_c^{(l)} \cdot \frac{\mathbf{p}_k^{(l)}}{\lVert \mathbf{p}_k^{(l)} \rVert_2} - b_k^{(l)}\right)\right)
   $$

   $$
   \mathrm{score}(k) = \frac{1}{|L|} \sum_{l \in L} \mathrm{TopKMean}_{t \in \mathrm{user}}\left(g_k^{(l)}(\mathbf{x}_t), 3\right), \qquad \mathcal{A}(q) = \mathrm{Top}_2\lbrace k \mid \mathrm{score}(k) \ge \theta_{\mathrm{gate}} \rbrace
   $$

2. **FFN Null-Space (`NREM / REM Sleep`)** — 담당 도메인 밖의 입력($\mathcal{X}_{\mathrm{neg}}$)에서 $S_k^{(l)}$의 출력을 0으로 눌러 OOD 및 Multi-Hop 간섭을 차단합니다 (`Qwen4-35B-FP8` 기준 $\lambda = 24$):

   $$
   \mathcal{L}_{\mathrm{null}}(k) = \lambda \cdot \frac{1}{|L|} \sum_{l \in L} \mathbb{E}_{\mathbf{x} \in \mathcal{X}_{\mathrm{neg}}}\left[\lVert S_k^{(l)}(\mathbf{x}) \rVert_2^2\right]
   $$

3. **Decode (`Stage 2`)** — 선택된 최대 2개 전문가 $\mathcal{A}(q)$만 Prefill 시점에 1회 로드한 뒤 동결된 베이스 MoE 출력에 직접 더해 디코드 중 SSD 읽기를 `0.00 MB`로 유지합니다:

   $$
   \mathbf{y}^{(l)} = \mathrm{BaseMoE}^{(l)}(\mathbf{x}) + \sum_{k \in \mathcal{A}(q)} S_k^{(l)}(\mathbf{x}), \qquad |\mathcal{A}(q)| \le 2
   $$

---

## 실험 결과 갤러리

모든 실험은 단일 로컬 머신(AMD Strix Halo Radeon 8060S `gfx1151`, 129.9 GB 통합 메모리, NVMe SSD, Fedora Linux, ROCm 7.1)에서 실행했으며 원시 JSON 로그는 [`results/`](results/)에 있습니다.

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="assets/fig1_pareto_200ood.png"><img src="assets/fig1_pareto_200ood.png" width="100%" alt="200-OOD 오작동률 대 지속학습 정확도 파레토 그래프"></a>
      <p><b>공개 벤치마크 &amp; 200-OOD 파레토 비교.</b> 10개 에피소드(SQuAD + CLINC150)와 공식 200-OOD 기준, 동일 <code>1.0%</code> OOD 오작동에서 LocalSleep은 <code>78.8%</code> CLINC를 유지(엄격 TF-IDF <code>28.8%</code>, CaLLM 덮어쓰기 <code>42.5%</code>).</p>
    </td>
    <td width="50%" valign="top">
      <a href="assets/fig2_lifelong_scaling.png"><img src="assets/fig2_lifelong_scaling.png" width="100%" alt="24-에피소드 스케일링 및 1000-전문가 스캔 마이크로벤치마크"></a>
      <p><b>24-에피소드 스케일링 &amp; 1,000-전문가 스캔.</b> 91.7% SSD 축출 환경에서도 Hot VRAM <code>120 MB</code> 고정, 라우팅 <code>100%</code>(24/24), MMLU 오작동 <code>0/30</code>. 1,000개 전문가 기준 Shadow VRAM <code>78.2 MB</code> / <code>2.86 ms</code>.</p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="assets/fig3_nvme_energy.png"><img src="assets/fig3_nvme_energy.png" width="100%" alt="Strix Halo APU 전력 및 NVMe 읽기량 실측 비교"></a>
      <p><b>실측 NVMe I/O &amp; APU 전력 감사.</b> 커널 <code>/proc/self/io</code>·<code>hwmon2</code>(20 Hz) 실측 결과 디코드 중 NVMe 읽기 <code>0.00 MB</code>, <code>L = 256</code> 에너지 증가 <code>+1.34%</code>, 정적 MoE 오프로딩 대비 읽기량 <code>4,079×~7,342×</code> 절감.</p>
    </td>
    <td width="50%" valign="top">
      <a href="assets/fig4_qwen4_multihop.png"><img src="assets/fig4_qwen4_multihop.png" width="100%" alt="Qwen4-35B-A3B-FP8 선형 어텐션 라우팅 및 Multi-Hop 인과 Ablation"></a>
      <p><b>Qwen4-35B-FP8 하이브리드 어텐션 &amp; Multi-Hop 해결.</b> GatedDeltaNet 선형 어텐션 15층 단독 라우팅 <code>30/30</code> 및 110-OOD 오작동 <code>0/110</code>. Null-Space 강화(<code>λ = 24</code>)로 Hyper-Connection 간섭을 제거해 Multi-Hop <code>4/6 → 6/6 (100%)</code> 달성.</p>
    </td>
  </tr>
</table>

---

## 아키텍처 교차 요약

| 아키텍처 | 베이스 모델 (점유 VRAM) | Hot 제한 | 단일 에피소드 | Shadow 라우팅 | Dual-Cold Multi-Hop | OOD 유지 (오작동) | 콜드 NVMe 로딩 |
|---|---|---:|---:|---:|---:|---:|---:|
| Dense (PoC) | `Qwen3-8B` (BF16, ~16 GB) | 2 / 5 | `83.3%` | Query-NLL `2.54×` | — | Gen `90.0%` (`1/10`) | `26.6 ms` |
| Pure Sparse MoE (128E) | `Qwen3-30B-A3B` (`Q8 29.6 GB`) | 2 / 5 | `96.7%` | `30/30` (`100%`) | `6/6` (`100%`) | Gen `90.0%` (`0/10`) | `19.3–31.8 ms` |
| Hybrid MoE (3:1 Linear/Indexed, Hyper-Conn, 256E, 20.5B N-gram) | `Qwen4-35B-A3B-FP8` (`FP8 55.2 GB`) | 2 / 5 | `100.0%` | `30/30` (`100%`) | `6/6` (`100%` strict) | Gen `80%` / MMLU-100 `73.0%` (`0/110`) | `32.8 ms` *(min `16.4 ms`)* |

---

## 상세 실험 수치

<details>
<summary><b>W1 — 공개 벤치마크 + 공식 200-OOD 전체 표 (Qwen3-30B-A3B)</b></summary>

- **Base (BF16)**: SQuAD `15.4%`, CLINC `15.0%`, MMLU-150 `79.3%` (119/150), GSM8K-50 `86.0%` (43/50)
- **Seq-SFT**: SQuAD `30.8%`, CLINC `68.8%`, MMLU **`0.0%`**, GSM8K **`5.0%`** (50-OOD)
- **`CaLLM`-Bounded (`cap=2`, No SSD)**: SQuAD `15.4%`, CLINC `40.0~42.5%`, OOD 오작동 `0~1/200`
- **무학습 Raw-Prototype + SSD**: SQuAD `50.0%`, CLINC `68.8%` (Rt `71.2%`), OOD 오작동 `0/200`
- **`LoRARetriever` (기본 `0.06` / 엄격 `0.33`)**: CLINC `82.5%` (OOD 오작동 `116/200`) / CLINC **`28.8%`** (OOD 오작동 `2/200`)
- **LocalSleep (BF16 Base / Q8 Base `29.6 GB` + Q8 SSD)**: SQuAD **`50.0%`**, CLINC **`78.8%`** (Rt `85.0%`), MMLU-150 **`79.3%`** (119/150 완전 일치), GSM8K-50 `86.0%` / `84.0%`, OOD 오작동 **`2/200 (1.0%)`**

</details>

<details>
<summary><b>W2 — 3-Seed × 3종 도착 순서 순열 결과 (Mean ± Std)</b></summary>

완전 Train-only 임계값 보정 기준 (`results/results_workshop_w2_3seed.json`):
- **단일 에피소드 (30문항)**: `91.11 ± 3.85%` (정순 `93.3%`, 교차 `86.7%`, 역순 `93.3%`)
- **Shadow 라우팅**: `93.33 ± 0.00%` (`28/30` 전 순열 동일)
- **Multi-Hop 라우팅 / 정답**: `88.9 ± 9.6%` / `72.2 ± 9.6%`
- **General (10) / MMLU-50 (Base `82%`) / OOD 오작동 (/60)**: `90.0 ± 0.0%` / `80.0 ± 0.0%` / `1.00 ± 0.00`
- **FFN 선택성 / 콜드 SSD / GTT**: `5.18 ± 0.12×` / `34.67 ± 1.04 ms` / `64.08 GB` 전 시드 고정

</details>

<details>
<summary><b>W3 &amp; W4 — 하드웨어 전력 실측, Qwen4 Ablation, Deep-Sleep Compaction</b></summary>

- **W3 (`L = 256`, 3회 평균)**: Base `2,274.9 J` vs 단일 Q8 `2,305.3 J` (`+1.34%`, OS 읽기 `15.06 MB`, 디코드 중 읽기 `0.00 MB`) / Multi-Hop 2-Cold `2,331.4 J` (`+2.48%`, OS 읽기 `30.12 MB`).
- **W4 (`Qwen4-35B-A3B-FP8`)**: 공식 110-OOD (`MMLU-100 73.0% + Gen 10`) 오작동 **`0/110`**. Multi-Hop Ablation: `A1(λ=8, 1.0)` `4/6` → `A2(0.7)` `4/6` → `A3(소프트 게이트)` `1/6` → `A4(하드 Top-1)` `4/6` → **`B1(λ=24, 1.0)` `6/6 (100% strict)`**.
- **Deep-Sleep Compaction (`Step 2`)**: `aurora_p1`(#1) + `aurora_p2`(#13) 2→1 병합(`57.2 s`) 시 용량 `-50%`, 결합 정확도 `83.3% → 100.0% (6/6)`.

</details>

---

## 빠른 실행

```bash
git clone https://github.com/taeyi-kim0802/LocalSleep.git
cd LocalSleep
pip install -r requirements.txt

python experiments/fetch_public_benchmarks.py
python experiments/fetch_ood_200.py
python scripts/generate_figures.py
```

개별 벤치마크 및 ROCm `gfx1151` 실행 옵션은 [English README](README.md#quick-start)를 참고해 주세요.

---

## 한계점 및 향후 과제

- **원문 암기(vs. RAG)**: Zero-Prior `SQuAD` 정확도는 `50.0%`(원논문 `48.9%` 상회)이나, 원문을 직접 주입하는 RAG(`84.6%`, 입력 토큰 `3.7~8×` 증가)보다는 낮습니다. 원문 정밀 검색은 RAG, 0-토큰 장기 스킬·도메인 지식은 LocalSleep이 분담하는 구조가 적합합니다.
- **자율 경계 분할 및 지식 수정**: 현재는 에피소드 단위를 수동으로 투입했습니다. 대화 스트림 자동 필터링과 기존 Cold 전문가의 모순 갱신(Belief Revision)은 향후 과제입니다.
- **실전 서빙 속도**: 현재는 순수 PyTorch 디퀀타이징 및 참조 구현 기반이므로, 일상 서빙 속도를 내려면 `llama.cpp` / `vLLM` / 융합 HIP 커널에 `15.1 MB` Q8 전문가와 `160 KB` Shadow Row를 통합해야 합니다.
- **Compaction 중복 탐지**: 소급 리프레시 이후 판별 행($\mathbf{r}_m$)은 직교화되므로 Zero-I/O 중복 탐지를 위해 원시 중심점($\mathbf{c}_m$, `4 KB`)을 함께 저장하는 설계가 필요합니다.

---

## Qwen4 실전 구현

위 연구 벤치마크를 바탕으로, [`localsleep/`](localsleep/) 패키지에 **Qwen4-35B-A3B-FP8 실사용 서빙 서버**를 구현했습니다. ROCm Triton/HIP 가속, 자율 Wake–Sleep 데몬, OpenAI 호환 API, 실시간 웹 콘솔, 그리고 **KV 캐시를 `4K`로 고정한 상태의 초장문 컨텍스트 처리**까지 단일 로컬 머신에서 동작합니다.

### 주요 구성 요소

| 구성 요소 | 실전 구현 내용 |
|---|---|
| **ROCm 고속 디코드 엔진** ([`qwen4_kernels.py`](localsleep/qwen4_kernels.py)) | Autograd-safe Triton Block-FP8 MoE + 2단계 **Sparse GQA Flash-Decoding** + GPU `slot_scales` 기반 고정 Dual Sleep 슬롯(`Base-Only ↔ 1 전문가 ↔ 2 전문가` 전환 시 **HIP `CUDAGraph` 재캡처 0회**). `ctx=4096`, `GTT 57.6 GB`에서 `15.2~16.0 tok/s` 유지. |
| **자율 Wake–Sleep 데몬** ([`wake_sleep_daemon.py`](localsleep/wake_sleep_daemon.py)) | `Query-NLL` surprise 및 기억 지시어 기반 자동 Wake 수집, 수면 전 즉시 회상을 위한 Day-0 작업 기억 브리지, 유휴/수동 **Sleep v2**(`λ = 24`), **기억 수정(Belief Revision)**, **2→1 Deep-Sleep 압축**, 파일 무삭제 **망각(Forget → `_archive/` 이동)** 지원. |
| **고정 `4K` 초장문 컨텍스트** ([`runtime.py`](localsleep/runtime.py), [`memory_store.py`](localsleep/memory_store.py)) | `StaticCache(4096)`과 HIP Graph를 확장하지 않고 초장문을 처리합니다: **(1) 초장문 문서·파일 청크 학습(`POST /api/ingest`)**으로 긴 텍스트/파일을 자연 청크(`~2,200자`, 오버랩 160자)로 분할해 형제 청크 상호 억제 없는 Shadow Router로 영구 응고, **(2) 대화 `4K` 자동 롤오버**로 컨텍스트 초과 시 가장 오래된 턴을 `sha1` 중복 제거 후 Wake 버퍼로 자동 이관해 동일 턴 즉시 회상 및 수면 응고. |
| **Thinking 제어 & 웹 콘솔** ([`server.py`](localsleep/server.py), [`ui/index.html`](localsleep/ui/index.html)) | Qwen4 `reasoning_effort`(`off` / `low` / `high` / `xhigh`), `</think>` 토큰 ID 기반 정확한 스트리밍 분리(`reasoning_content` / `content`), 출력 최대 `3584 tok`(기본 `2048`), XSS-safe 마크다운 표·코드 블록 및 접이식 `<details>` 생각 과정 UI, OpenAI `/v1/chat/completions`, Prometheus `/metrics` 제공. |

### 실장비 End-to-End 검증 결과 (AMD Strix Halo `gfx1151`, `ctx=4096`)

| 검증 항목 | 실측 결과 |
|---|---|
| **Thinking 강도별 분리 & 마크다운 완결** (`off` / `low` / `high`, `max_tokens=2048`) | `15.98 tok/s`, `</think>` 경계 100% 분리, 표·코드 블록 끊김 없이 `finish_reason=stop` 완료 |
| **7단계 프로덕션 E2E** ([`scripts/verify_localsleep.py`](scripts/verify_localsleep.py)) | `7/7 PASS` — Day-0 즉시 회상 → Sleep v2(`15.1 MB` Q8, `Sel=5.10×`) → Shadow 회상(`0.9368`) → Belief Revision(`Sel=4.50×`) → `_archive/` 무삭제 정리 |
| **`4K` 대화 초과 자동 롤오버 & 중복 방지** | `4K` 초과 멀티턴 대화 시 오래된 `8`개 메시지 자동 롤오버(`prompt_tokens=2998 < 4096`), 첫 턴 사실 동일 턴 즉시 회상, 재전송 시 신규 중복 `0`건 |
| **초장문 청크 수집 → Cold NVMe 스왑 회상** | `6,428자` 문서(4청크) Sleep 전 Day-0 즉시 회상, Sleep 응고 후 `day0=0` 상태에서 Cold NVMe 페이지 폴트(`37.96 ms`, `15.15 tok/s`)로 Part 4 회상(`score=0.7423 > gate=0.386`), OOD `0.057~0.097`(`base_ood`, 폴트 `0`) |

### 실전 서버 실행

```bash
# 1. LocalSleep 실전 서버 실행 (:8737 — 웹 콘솔 + OpenAI /v1 API)
python scripts/serve_localsleep.py \
  --model-path "${QWEN4_MODEL_PATH:-Qwen/Qwen4-35B-A3B-FP8}" \
  --state-dir ./localsleep_state \
  --port 8737 \
  --max-cache-len 4096 \
  --max-hot-experts 2 \
  --idle-minutes 15

# 2. 브라우저에서 실시간 콘솔 접속
#    http://127.0.0.1:8737/

# 3. 7단계 라이브 E2E 검증 실행
python scripts/verify_localsleep.py --base-url http://127.0.0.1:8737
```
