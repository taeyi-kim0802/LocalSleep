# LocalSleep

**VRAM 증가나 기존 성능 손실 없이, NVMe 전문가 페이징으로 로컬 양자화 MoE(Qwen3-30B / Qwen4-35B-FP8)를 수면 학습합니다.**

> [English README (Full Details & Reproduction)](README.md)

---

## 개요

로컬 환경에서 LLM에 새로운 지식을 계속 학습시키려고 하면 세 가지 벽에 부딪힙니다.

1. 컨텍스트에 넣는 방식은 세션이 끝나면 기억이 사라지고, RAG를 쓰면 입력 토큰이 크게 늘어납니다.
2. 일반 순차 파인튜닝(SFT)을 반복하면 기존 지식을 빠르게 잊어버립니다. 실제 테스트에서 `Qwen3-30B`와 `Qwen4-35B-FP8` 모두 공식 MMLU 정확도가 `66~70%`에서 `0%`까지 떨어졌습니다.
3. Google의 [*Language Models Need Sleep*](https://arxiv.org/abs/2606.03979)처럼 에피소드마다 새 전문가를 추가하면 망각은 줄어들지만, VRAM 사용량이 전문가 수에 비례해 계속 커져 단일 로컬 머신에서는 감당하기 어렵습니다.

**LocalSleep**은 이 문제를 OS의 가상 메모리 구조로 풀어낸 실험 코드 및 결과 저장소입니다.

- **양자화 베이스 모델 고정**: `Qwen3-30B-A3B` (Weight-Only Q8, `29.6 GB`) 및 `Qwen4-35B-A3B-FP8` (네이티브 Block-FP8, `55.2 GB`) 베이스를 동결해 VRAM에 상주시키고, 그 위에서 실시간으로 Wake–Sleep 학습을 수행합니다.
- **NVMe SSD 스왑 및 Hot VRAM 상한 고정**: 수면 단계에서 통합된 `15.1 MB`(Q8) SwiGLU 전문가 중 사용 빈도가 낮은 것은 NVMe SSD로 축출하고, VRAM에는 최대 2슬롯(`120 MB`)만 유지합니다.
- **Shadow Router Row (`160 KB / 전문가`)**: 무거운 FFN 가중치는 SSD로 내리되, 상위 20개 레이어의 경량 라우터 행(`160 KB`, BF16 전문가 대비 384배 압축)만 VRAM에 남겨둡니다. 별도 외부 리트리버나 벡터 DB 없이 Prefill 1회 통과만으로 Hot/Cold 전체 전문가를 동시에 스캔합니다.
- **Prefill 1회 페이징 / 디코드 I/O 0 MB**: 필요한 Cold 전문가만 Prefill 시점에 NVMe에서 한 번 불러온 뒤(`19~38 ms`), 실제 토큰 생성(Decode) 중에는 디스크 I/O가 전혀 발생하지 않습니다.
- **이중 직교성 & Deep-Sleep Compaction**: 라우터 소급 리프레시(FFN 미수정)와 `<0.5 ms` FFN Null-Space 직교성 손실을 함께 적용해 OOD 오작동과 다중 전문가 간섭을 억제하며, 쪼개진 Cold 전문가 2개를 1슬롯으로 병합(Compaction)할 수 있습니다.

---

## 주요 실험 결과

모든 실험은 단일 로컬 머신(AMD Strix Halo Radeon 8060S `gfx1151`, 129.9 GB 통합 메모리, NVMe SSD, Fedora Linux, ROCm 7.1)에서 실행했으며, 모든 원시 로그는 [`results/`](results/)에 포함되어 있습니다.

### 1. 3개 아키텍처 교차 검증 (`max_hot = 2 / 5`)

| 아키텍처 | 모델 (VRAM 점유) | 단일 에피소드 | Shadow 라우팅 | Dual-Cold Multi-Hop | OOD 유지 (오작동) | 콜드 NVMe 로딩 |
|---|---|---:|---:|---:|---:|---:|
| Dense (PoC) | `Qwen3-8B` (BF16, ~16 GB) | `83.3%` *(Base 0%, SFT 36.7%)* | Query-NLL `2.54×` | — | Gen `90.0%` (`1/10`) | `26.6 ms` |
| Pure Sparse MoE (128E) | `Qwen3-30B-A3B` (BF16 `57.6 GB` / **Q8 `29.6 GB`**) | **`96.7%`** *(Base 0%, SFT 20.0%)* | **`30/30` (`100%`)** | **`6/6` (`100%`)** | Gen `90.0%` (**`0/10`**) | `19.3–31.8 ms` |
| Hybrid MoE (3:1 Linear/Indexed Attn, Hyper-Conn, 256E, 20.5B N-gram) | **`Qwen4-35B-A3B-FP8`** (**네이티브 FP8 `55.2 GB`**) | **`100.0%`** *(Base 0%, SFT 23.3%)* | **`30/30` (`100%`)** | **`6/6` (`100%` strict)** *(HC `λ=24`)* | Gen `80.0%` / **MMLU-100 `73.0%`** (**`0/110`**) | `32.8 ms` *(min `16.4 ms`)* |

### 2. 공개 벤치마크 및 검증 요약

- **공개 벤치마크 + 200-OOD 대결 (`W1`, `Qwen3-30B-A3B`, `max_hot = 2 / 10`)**:
  - 10개 에피소드(Zero-Prior `SQuAD v1.1` 5개 + `CLINC150` 5도메인/20클래스) + 공식 OOD 200문항(18과목 `MMLU 150` + `GSM8K 50`).
  - 동일 `120 MB` 한도에서 SSD 없이 덮어쓰는 `CaLLM` 방식은 `SQuAD 15.4%` / `CLINC 42.5%`로 하락한 반면, LocalSleep은 **`50.0%` / `78.8%`**를 유지했습니다.
  - 동일 `1.0% (2/200)` OOD 오작동 기준에서 외부 TF-IDF(`LoRARetriever`)는 `CLINC 28.8%`로 무너졌고, 무학습 Raw-Prototype은 `68.8%`에 그쳤습니다.
  - Q8 베이스(`-48.4%` VRAM)는 18과목 **MMLU-150 `79.3%` (119/150)**로 BF16과 정확히 일치했습니다.
- **3-Seed × 3종 도착 순서 순열 (`W2`, 완전 Train-only 임계값 보정)**:
  - 정순(`1→5`), 교차(`3-1-5-2-4`), 역순(`5→1`) 3회 평균: Private **`91.11 ± 3.85%`**(정순 `93.3%` = 역순 `93.3%`), Routing **`93.33 ± 0.00%`**, OOD 오작동 **`1.00 ± 0.00 / 60`**, `GTT 64.08 GB` 전 시드 고정.
- **24-에피소드 장기 스케일링 & 1,000-전문가 스캔 (`Step 2`)**:
  - 24개 에피소드(`91.7%` SSD 축출) 내내 Hot VRAM **`120.0 MB`** 고정, 라우팅 **`100.0%` (24/24)**, MMLU OOD 오작동 **`0/30`**.
  - 1,000개 전문가 벡터화 스캔: Shadow VRAM **`78.2 MB`**, 20층 스캔 **`2.86 ms`**, Q8 SSD 풀 `14.74 GB`.
  - Deep-Sleep Compaction(`2→1` 병합): 분할된 Cold 전문가 2개를 1슬롯(`15.1 MB`)으로 합쳐 용량 50% 절감 및 결합 정확도 **`83.3% → 100.0%`**.
- **하드웨어 NVMe I/O 및 APU 전력 실측 (`W3`)**:
  - Linux `/proc/self/io`와 Strix Halo `hwmon2`(20 Hz) 실측 결과, 디코드 중 NVMe 읽기는 **`0.00 MB`**, `L = 256` 토큰 기준 APU 에너지 증가분은 **`+1.34%`**였습니다.
  - 매 토큰 정적 베이스 MoE를 SSD에서 읽는 방식(낙관적 75% 캐시 히트 기준) 대비 NVMe 읽기량을 **`4,079×` (`Qwen4`) ~ `7,342×` (`Qwen3`)** 줄였습니다.
- **`Qwen4-35B-A3B-FP8` 아키텍처 분석 (`Step 3` + `W4`)**:
  - 상위 20층 중 **GatedDeltaNet `linear_attention` 15층 단독**으로도 라우팅 `30/30 (100%)`을 달성해 `indexed_attention` 5층보다 약간 더 선명한 분리를 보였고, 110-OOD 오작동은 **`0/110 (0.00%)`**이었습니다.
  - Hyper-Connections 잔차 증폭으로 발생한 Multi-Hop 간섭(`4/6`)은 학습 시 FFN Null-Space 가중치를 3배 강화(`λ = 24`)함으로써 **`6/6 (100% strict)`**으로 해결됨을 통제 실험으로 확인했습니다.

*(4종 상세 그래프는 [`assets/`](assets/) 및 [영문 README.md](README.md)에 수록되어 있습니다.)*

---

## 한계점 및 향후 과제

1. **원문 1회 암기 성능(vs. RAG)**: Zero-Prior `SQuAD` 정확도는 `50.0%`(원논문 `48.9%` 재현·상회)이지만, 원문을 직접 넣는 RAG(`84.6%`, 입력 토큰 `3.7~8×` 증가)보다는 낮습니다. 원문 정밀 검색은 RAG에 맡기고, 반복 스킬·도메인 지식·개인 설정을 0-토큰으로 내재화하는 보완 구조가 적합합니다.
2. **자율 경계 분할 및 지식 수정**: 현재 실험에서는 에피소드 단위를 수동으로 나누어 투입했습니다. 일상 대화 스트림에서 기억할 내용을 자동으로 걸러내고, 기존 Cold SSD 전문가의 오래된 사실을 모순 없이 갱신하는 기능은 추가 연구가 필요합니다.
3. **실사용 추론 속도**: 현재 구현은 ROCm 호환성과 학습 검증을 위해 순수 PyTorch 디퀀타이징 및 참조 구현을 사용하므로 생성 속도가 느립니다. 실전 서빙을 위해서는 `15.1 MB` Q8 전문가와 `160 KB` Shadow Row를 `llama.cpp` / `vLLM` / 융합 HIP 커널에 연동해야 합니다.
4. **Compaction 중복 탐지**: 소급 리프레시 이후 판별적 라우터 행($\mathbf{r}_m$)은 상호 직교화되므로, Zero-I/O 중복 탐지를 위해서는 원시 도메인 중심점($\mathbf{c}_m$, `4 KB`)을 함께 저장하는 것이 안전합니다.

---

## 빠른 실행

```bash
git clone https://github.com/taeyi-kim0802/LocalSleep.git
cd LocalSleep
pip install -r requirements.txt

# 공개 데이터셋 준비
python experiments/fetch_public_benchmarks.py
python experiments/fetch_ood_200.py

# 그래프 4종 재생성 (results/*.json 기반)
python scripts/generate_figures.py
```

개별 벤치마크 실행 방법과 ROCm 환경 변수 설정은 [README.md](README.md#4-quickstart--reproduction)를 참고해 주세요.
