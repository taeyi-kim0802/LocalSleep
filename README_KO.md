# LocalSleep (한국어 요약)

**로컬 양자화 LLM에 평생 기억을 — 자는 동안 새 지식을 학습하고, 안 쓰는 전문가는 NVMe SSD(`15 MB` Q8)로 스왑해 VRAM을 $O(1)$로 고정합니다.**

> **[Full English Documentation & Reproduction Guide](README.md)**

**LocalSleep** (*Shadow-Row Native MoE Sleep with NVMe Virtual Memory*)은 Google Research의 *Language Models Need Sleep* ([arXiv:2606.03979](https://arxiv.org/abs/2606.03979))이 가진 **무한 $O(N)$ VRAM 증가 한계**를 해결하여, **단일 로컬 워크스테이션(AMD Strix Halo 128 GB, ROCm 7.1)의 양자화 초대형 MoE(`Qwen3-30B-A3B` Q8 / `Qwen4-35B-A3B-FP8`)에서 망각과 메모리 폭증 없이 수면 기반 지속 학습**을 구현·검증한 연구 코드 및 원시 실험 로그입니다.

---

## 핵심 기여 5가지

1. **OS 가상 메모리형 NVMe SSD 전문가 페이징 ($O(1)$ Hot VRAM)**:
   - 동결된 양자화 베이스 MoE(`Q8` `29.6 GB` / 네이티브 `FP8` `55.2 GB`)는 VRAM에 상주시키고, 수면 학습으로 생성된 `15.1 MB`(Q8) 전문가 중 활성도가 낮은 전문가는 NVMe SSD로 축출(Hot VRAM **`120 MB` 엄격 고정**).
2. **VRAM 상주 Shadow Router Row (`160 KB/expert`, 384× 압축, 외부 검색기 0개)**:
   - 축출된 Cold SSD 전문가까지 포함해 **단일 Prefill 통과로 1,000개 전문가를 `2.86 ms` (`78.2 MB` VRAM)에 스캔**.
3. **Prefill 1회 페이징(`19–38 ms`) + 디코드 중 SSD I/O `0.00 MB`**:
   - Strix Halo 실제 커널 `/proc/self/io` 및 `hwmon2` 20 Hz 전력 실측 결과, `L=256` 기준 **APU 에너지 증가 `+1.34%`**, 정적 토큰당 MoE SSD 오프로딩(SNU IEEE CAL 2025 / Edge0) 대비 **NVMe 읽기량 `4,079× ~ 7,342×` 절감**.
4. **이중 직교성(Dual-Level Orthogonality) & Deep-Sleep Compaction (2→1 병합)**:
   - 라우터 대조적 소급 리프레시(FFN 미수정) + `<0.5 ms` FFN Null-Space 직교성 손실로 OOD 붕괴(`Seq-SFT MMLU 0%`)를 완전히 차단하고, 콜드 전문가 2개를 1슬롯으로 병합해 스토리지 50% 절감 및 정확도 향상(`83.3% → 100.0%`).
5. **3대 LLM 아키텍처 교차 실증 + `Qwen4-35B-A3B-FP8` 최초 검증**:
   - **Dense (`Qwen3-8B`) → Pure MoE (`Qwen3-30B-A3B`) → 차세대 3:1 GatedDeltaNet 선형 어텐션 + Hyper-Connections + 20.5B N-gram `ple` (`Qwen4-35B-A3B-FP8`)**까지 무수정 이식.
   - `Qwen4` 선형 어텐션 15층 단독 라우팅 **`30/30 (100%)`**, 공식 **110-OOD (`MMLU 100 + Gen 10`) 오작동 `0/110 (0.00%)`**, Hyper-Connection Null-Space 강화(`λ=24`)로 Dual-Cold Multi-Hop **`6/6 (100% strict)`** 달성.

---

## 주요 실험 결과 요약 (전체 원시 로그는 `results/` 참조)

- **W1 (200-OOD + 최신 베이스라인 대결, `Qwen3-30B-A3B`, `max_hot=2/10`)**:
  - `CaLLM`-Bounded Overwrite (No SSD): SQuAD `15.4%`, CLINC `42.5%` → **Ours: `50.0%` / `78.8%`**
  - 동일 `1.0% (2/200)` OOD 오작동 기준 `LoRARetriever`(CLINC `28.8%`) 대비 **`+50.0%p` 파레토 지배**, 무학습 Raw-Prototype(`68.8%`) 대비 **`+10.0%p`**
  - Q8 INT8 베이스(`-48.4%` VRAM): 18과목 **MMLU-150 `79.3%` (119/150) BF16과 완전 일치**
- **W2 (3-Seed × 3종 도착 순서 순열, 완전 Zero-Test-Leakage 보정)**:
  - Private **`91.11 ± 3.85%`** (정순 `93.3%` = 역순 `93.3%`), Routing **`93.33 ± 0.00%`**, OOD 오작동 **`1.00 ± 0.00 / 60`**, FFN 선택성 **`5.18 ± 0.12×`**, `GTT 64.08 GB` 전 시드 완전 고정
- **W3 (하드웨어 NVMe I/O & APU 전력 실측)**:
  - 디코드 중 NVMe 읽기 **`0.00 MB`**, `L=256` 에너지 오버헤드 **`+1.34%`**, 정적 MoE 대비 **`4,079×~7,342×`** I/O 절감
- **W4 (`Qwen4-35B-A3B-FP8` 네이티브 FP8 실시간 학습)**:
  - 단일 에피소드 **`100.0%` (30/30)**, 공식 **MMLU-100 `73.0%`** & **OOD 오작동 `0/110`**, Hyper-Connection `λ=24`로 Dual-Cold Multi-Hop **`4/6 → 6/6 (100% strict)`** 인과 입증

자세한 실행 방법, 아키텍처 다이어그램, 4종 그래프 및 정직한 한계 분석은 [README.md](README.md)를 참조해 주세요.
