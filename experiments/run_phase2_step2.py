"""
Phase 2 Step 2: 24-Episode Lifelong Scaling + 1,000-Expert Shadow-Row Microbenchmark + Deep-Sleep Compaction.

Experiments on Qwen3-30B-A3B-Instruct-2507 (max_hot_experts = 2 -> 91.7% evicted to NVMe SSD!):
  1. 24 Sequential Continual Episodes built from real official public datasets:
       - 14 distinct official SQuAD v1.1 articles (passages + self-generated study QAs)
       - 6 distinct official CLINC150 domains (banking, travel, work, auto, dining, home/utility)
       - 2 intentionally split overlapping episode pairs (4 episodes):
           * Pair A: `aurora_part1` (facts 1..3) + `aurora_part2` (facts 4..6) — same domain split across time!
           * Pair B: `clinc_bank_p1` (`transfer`, `balance`) + `clinc_bank_p2` (`freeze_account`, `routing`)!
     Measures scaling curves at N = 4, 8, 12, 16, 20, 24:
       - Flat O(1) VRAM / GTT & Hot Expert MB vs linear SSD Q8 Pool MB & Shadow RAM KB
       - Shadow-Row Routing Top-1 Accuracy & MMLU OOD False Triggers
       - Cold NVMe SSD Page-Fault Latency (ms)
  2. 1,000-Expert Shadow-Row Scaling Microbenchmark (N = 10, 50, 100, 500, 1000):
       - Measures exact VRAM footprint (MB) and Prefill Shadow-Scan compute overhead (ms) up to 1,000 experts!
  3. Deep-Sleep Compaction (Zero-SSD-Read Overlap Detection + 2->1 Cold Expert Merging):
       - Computes 24x24 Shadow-Row cosine similarity matrix purely in VRAM (0 SSD reads!)
       - Verifies overlapping pairs (Pair A & Pair B) surface as Top similarity pairs
       - Pages in each pair from SSD, merges via Teacher=(Base + E_a + E_b) -> Single Compacted Expert E_merged
       - Compares accuracy BEFORE compaction (2 separate experts, 30.2MB SSD) vs AFTER compaction (1 expert, 15.1MB SSD)!
"""

import os
import sys
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (os.path.join(_REPO_ROOT, 'src'), os.path.join(_REPO_ROOT, 'experiments')):
    if _p not in sys.path:
        sys.path.insert(0, _p)
_WORK_DIR = os.environ.get('SLEEP_MOE_WORKDIR', _REPO_ROOT)

import json
import os
import random
import re
import statistics
import time
import urllib.request
from collections import defaultdict
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from moe_dataset import EPISODES, NEGATIVE_CALIB_TEXTS
from moe_dataset_v2 import EPISODES_V2
from moe_sleep_engine import _batch_distill_kl, _generate_ids, prepare_masked_batch
from moe_sleep_engine_v2 import (
    _ffn_null_space_loss,
    extract_raw_and_centered_tokens,
    retroactive_shadow_refresh,
)
from run_moe_experiment import check_sub, get_gtt_gb
from run_phase2_step1 import (
    SYS_CLINC,
    SYS_MMLU,
    SYS_SQUAD,
    clinc_match,
    format_chat,
    format_user_only,
    mmlu_match,
    self_study_generate_squad_qas,
    squad_match,
    timed_generate,
    wake_train_pairs,
)
from shadow_moe import ShadowMoEController, ShadowRouterRow

MODEL_PATH = os.environ.get("QWEN3_MODEL_PATH", "Qwen/Qwen3-30B-A3B-Instruct-2507")
DATA_PATH = os.path.join(_WORK_DIR, "public_data_raw.json")
SSD_DIR = os.path.join(_WORK_DIR, "ssd_experts_phase2_step2")
RESULT_PATH = os.path.join(_WORK_DIR, "results_phase2_step2.json")


def load_extra_clinc_domains():
    """Fetch 4 additional official CLINC150 domains (for 24-episode diversity) + split banking pair."""
    url = "https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json"
    req = urllib.request.Request(url, headers={"User-Agent": "sleep-moe-research/1.0"})
    raw = json.loads(urllib.request.urlopen(req, timeout=30).read().decode("utf-8"))
    tr_map, te_map = defaultdict(list), defaultdict(list)
    for text, label in raw["train"]:
        tr_map[label].append(text.strip())
    for text, label in raw["test"]:
        te_map[label].append(text.strip())

    # 6 distinct domains + 2 split banking episodes (Pair B for Compaction!)
    specs = [
        ("clinc_bank_p1", ["transfer", "balance"]),
        ("clinc_travel", ["book_flight", "carry_on", "lost_luggage"]),
        ("clinc_work", ["pto_request", "w2", "payday"]),
        ("clinc_auto", ["tire_pressure", "oil_change_when", "jump_start"]),
        ("clinc_dining", ["recipe", "calories", "restaurant_reservation"]),
        ("clinc_home", ["smart_home", "shopping_list", "todo_list"]),
        ("clinc_credit", ["credit_score", "credit_limit", "rewards_balance"]),
        ("clinc_bank_p2", ["freeze_account", "routing"]),
    ]
    out = []
    for eid, intents in specs:
        tr = [{"text": t, "intent": nm} for nm in intents for t in tr_map[nm][:5]]
        te = [{"text": t, "intent": nm} for nm in intents for t in te_map[nm][:3]]
        out.append({"eid": eid, "intents": intents, "train": tr, "test": te})
    return out


def sleep_consolidate_streamlined(
    ctrl: ShadowMoEController,
    eid: str,
    domain_name: str,
    replay_prompts: List[str],
    pos_index_texts: List[str],
    neg_raw_tokens: Dict[int, torch.Tensor],
    ep_pos_ctr_cache: Dict[str, Dict[int, torch.Tensor]],
    base_neg_ctr: Dict[int, torch.Tensor],
    steps: int = 12,
    lr_ffn: float = 6e-4,
    null_space_weight: float = 8.0,
    max_replay_toks: int = 36,
) -> Dict:
    """Streamlined Sleep v2 (~45-60s/episode) for 24-episode lifelong scaling tests."""
    t0 = time.perf_counter()
    pos_raw, pos_ctr = extract_raw_and_centered_tokens(ctrl, pos_index_texts, format_user_only)
    init_protos = {lidx: F.normalize(toks.float().mean(dim=0), dim=-1) for lidx, toks in pos_ctr.items()}

    # Teacher (`wake_fast`) self-replay
    ctrl.set_mode("wake_fast")
    teacher_dreams = []
    with torch.no_grad():
        for p_str in replay_prompts:
            p_ids = ctrl.tokenizer(p_str, return_tensors="pt", add_special_tokens=False)["input_ids"].to(ctrl.device)
            full_ids = _generate_ids(ctrl.model, ctrl.tokenizer, p_ids, max_new_tokens=max_replay_toks, do_sample=False)
            teacher_dreams.append((p_ids, full_ids, p_ids.shape[1]))
    teacher_seqs_all = [(f, pl) for _, f, pl in teacher_dreams]

    ctrl.allocate_sleep_expert(eid, init_protos=init_protos, init_bias=0.30)
    ctrl.set_trainable_sleep(eid, train_router=False)
    ffn_params, _ = ctrl.sleep_expert_parameters(eid, include_router=False)
    opt = torch.optim.AdamW(ffn_params, lr=lr_ffn, weight_decay=0.01)

    pos_rms, neg_rms = 0.0, 0.0
    for step in range(steps):
        opt.zero_grad()
        sub_off = teacher_seqs_all if len(teacher_seqs_all) <= 10 else random.sample(teacher_seqs_all, 10)
        loss_off = _batch_distill_kl(ctrl, sub_off, eid, mode_kl="forward", temperature=1.5, use_gate_in_train=False)
        (0.75 * loss_off).backward()

        # On-policy Student rollout (3 steps)
        if step in (3, 7, 10):
            p_ids, _, p_len = teacher_dreams[step % len(teacher_dreams)]
            ctrl.set_mode("train_sleep", active_eid=eid, use_gate_in_train=False)
            with torch.no_grad():
                s_full = _generate_ids(ctrl.model, ctrl.tokenizer, p_ids, max_new_tokens=min(28, max_replay_toks), do_sample=True, temperature=0.7)
            loss_on = _batch_distill_kl(ctrl, [(s_full, p_len)], eid, mode_kl="reverse", temperature=1.5, use_gate_in_train=False)
            (0.25 * loss_on).backward()

        null_loss, pos_rms, neg_rms = _ffn_null_space_loss(ctrl, eid, neg_raw_tokens, pos_raw, sample_k=200)
        (null_space_weight * null_loss).backward()
        torch.nn.utils.clip_grad_norm_(ffn_params, 1.0)
        opt.step()

    ctrl.reset_wake_memory()
    evicted = ctrl.register_and_enforce_cap(eid, domain_name)
    ep_pos_ctr_cache[eid] = pos_ctr

    return {
        "sleep_s": time.perf_counter() - t0,
        "pos_raw": pos_raw,
        "pos_ctr": pos_ctr,
        "selectivity": pos_rms / max(neg_rms, 1e-6),
        "evicted": evicted,
    }


def deep_sleep_compact_pair(
    ctrl: ShadowMoEController,
    eid_a: str,
    eid_b: str,
    merged_eid: str,
    merged_domain: str,
    replay_prompts: List[str],
    pos_raw_merged: Dict[int, torch.Tensor],
    pos_ctr_merged: Dict[int, torch.Tensor],
    neg_raw_tokens: Dict[int, torch.Tensor],
    max_replay_toks: int = 44,
    steps: int = 18,
) -> Dict:
    """
    Deep-Sleep Compaction (2 Cold SSD Experts -> 1 Unified Expert, 50% SSD & Shadow RAM reduction!):
    1. Page-in both E_a and E_b from NVMe SSD into VRAM (`max_hot=2` fits both!).
    2. Use Teacher = `Base + E_a + E_b` (Null-Space Orthogonal composition!) to generate joint self-replay dreams.
    3. Train ONE new merged SwiGLU expert E_merged via off+on-policy GKD + FFN Null-Space Orthogonality.
    4. Remove E_a & E_b from active Page Table / Shadow Rows, register E_merged to SSD!
    """
    t0 = time.perf_counter()
    # 1. Load both cold experts from SSD
    _, _, lats = ctrl.ensure_experts_hot([eid_a, eid_b], use_q8_file=True)

    # 2. Generate joint Teacher dreams from (Base + E_a + E_b)
    ctrl.set_mode("dream_blend", blend_weights={eid_a: 1.0, eid_b: 1.0})
    teacher_dreams = []
    with torch.no_grad():
        for p_str in replay_prompts:
            p_ids = ctrl.tokenizer(p_str, return_tensors="pt", add_special_tokens=False)["input_ids"].to(ctrl.device)
            full_ids = _generate_ids(ctrl.model, ctrl.tokenizer, p_ids, max_new_tokens=max_replay_toks, do_sample=False)
            teacher_dreams.append((p_ids, full_ids, p_ids.shape[1]))

    # 3. Allocate E_merged (temporarily allow 3 experts during compaction, then evict & remove E_a, E_b)
    init_protos = {lidx: F.normalize(toks.float().mean(dim=0), dim=-1) for lidx, toks in pos_ctr_merged.items()}
    ctrl.allocate_sleep_expert(merged_eid, init_protos=init_protos, init_bias=0.30)
    ctrl.set_trainable_sleep(merged_eid, train_router=False)
    ffn_params, _ = ctrl.sleep_expert_parameters(merged_eid, include_router=False)
    opt = torch.optim.AdamW(ffn_params, lr=6e-4, weight_decay=0.01)

    pad_id = ctrl.tokenizer.pad_token_id if ctrl.tokenizer.pad_token_id is not None else ctrl.tokenizer.eos_token_id

    for step in range(steps):
        opt.zero_grad()
        sub = teacher_dreams if len(teacher_dreams) <= 10 else random.sample(teacher_dreams, 10)
        valid = [(seq, pl) for _, seq, pl in sub if seq.shape[1] > pl + 1]
        if valid:
            max_len = max(seq.shape[1] for seq, _ in valid)
            bsz = len(valid)
            batch_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=ctrl.device)
            attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=ctrl.device)
            resp_mask = torch.zeros((bsz, max_len - 1), dtype=torch.bool, device=ctrl.device)
            for i, (seq, pl) in enumerate(valid):
                L = seq.shape[1]
                batch_ids[i, :L] = seq[0]
                attn_mask[i, :L] = 1
                resp_mask[i, pl - 1 : L - 1] = True

            # Teacher = Base + E_a + E_b
            ctrl.set_mode("dream_blend", blend_weights={eid_a: 1.0, eid_b: 1.0})
            with torch.no_grad():
                t_logits = ctrl.model(input_ids=batch_ids, attention_mask=attn_mask, use_cache=False).logits[:, :-1, :][resp_mask].float()
            # Student = Base + E_merged
            ctrl.set_mode("train_sleep", active_eid=merged_eid, use_gate_in_train=False)
            s_logits = ctrl.model(input_ids=batch_ids, attention_mask=attn_mask, use_cache=False).logits[:, :-1, :][resp_mask].float()

            T = 1.5
            t_lp = F.log_softmax(t_logits / T, dim=-1)
            s_lp = F.log_softmax(s_logits / T, dim=-1)
            kl = (t_lp.exp() * (t_lp - s_lp)).sum(dim=-1).mean() * (T ** 2)
            kl.backward()

        null_loss, _, _ = _ffn_null_space_loss(ctrl, merged_eid, neg_raw_tokens, pos_raw_merged, sample_k=200)
        (8.0 * null_loss).backward()
        torch.nn.utils.clip_grad_norm_(ffn_params, 1.0)
        opt.step()

    # 4. Retire old pair (eid_a, eid_b) from VRAM & active page table (keep files on disk per Zero-Deletion policy!)
    for old in (eid_a, eid_b):
        for blk in ctrl.blocks.values():
            blk.evict_hot_expert(old)
            if old in blk.shadow_rows:
                del blk.shadow_rows[old]
        if old in ctrl.hot_eids:
            ctrl.hot_eids.remove(old)
        if old in ctrl.page_table:
            del ctrl.page_table[old]

    ctrl.register_and_enforce_cap(merged_eid, merged_domain)
    return {
        "compaction_time_s": time.perf_counter() - t0,
        "load_pair_ms": sum(lats),
        "merged_q8_mb": ctrl.page_table[merged_eid].size_mb_q8,
    }


@torch.no_grad()
def run_shadow_1000_microbenchmark(ctrl: ShadowMoEController) -> List[Dict]:
    """
    Pure VRAM + Prefill Shadow-Scan Latency Scaling Microbenchmark for N = 10, 50, 100, 500, 1000 Shadow Rows!
    Vectorizes all N shadow rows per layer as a single matrix [N, 2048] (exact production implementation).
    """
    sample_x = torch.randn(1, 32, ctrl.hidden_dim, device=ctrl.device, dtype=torch.bfloat16)
    x_norm = F.normalize(sample_x.float(), dim=-1).to(torch.bfloat16)
    n_layers = len(ctrl.blocks)

    rows = []
    for N in [10, 50, 100, 500, 1000]:
        # Pre-allocate vectorized Shadow Router banks across all 20 layers in bf16
        protos = [F.normalize(torch.randn(N, ctrl.hidden_dim, device=ctrl.device, dtype=torch.bfloat16), dim=-1) for _ in range(n_layers)]
        biases = [torch.full((N,), 0.30, device=ctrl.device, dtype=torch.bfloat16) for _ in range(n_layers)]
        vram_mb = sum(p.numel() * p.element_size() + b.numel() * b.element_size() for p, b in zip(protos, biases)) / (1024 * 1024)

        # Warmup
        for l in range(n_layers):
            _ = torch.sigmoid(12.0 * (torch.matmul(x_norm, protos[l].T) - biases[l]))
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        iters = 50
        for _ in range(iters):
            for l in range(n_layers):
                g = torch.sigmoid(12.0 * (torch.matmul(x_norm, protos[l].T) - biases[l]))
                _ = torch.topk(g[0], k=3, dim=0).values.mean(dim=0)
        torch.cuda.synchronize()
        scan_ms = (time.perf_counter() - t0) * 1000.0 / iters
        ssd_gb = N * 15.09 / 1024.0
        rows.append({"N_experts": N, "shadow_vram_mb": round(vram_mb, 3), "shadow_scan_ms": round(scan_ms, 3), "ssd_q8_pool_gb": round(ssd_gb, 2)})
        print(f"  [1000-Scale] N={N:4d} experts | ShadowVRAM={vram_mb:6.2f}MB | 20-Layer Scan={scan_ms:5.3f}ms | SSD(Q8)={ssd_gb:5.2f}GB", flush=True)
        del protos, biases
    torch.cuda.empty_cache()
    return rows


def main():
    random.seed(42)
    torch.manual_seed(42)

    print("=" * 80, flush=True)
    print("Phase 2 Step 2: 24-Episode Lifelong Scaling + 1000-Expert Benchmark + Compaction", flush=True)
    print("=" * 80, flush=True)

    with open(DATA_PATH, encoding="utf-8") as f:
        raw_pub = json.load(f)
    clinc_8 = load_extra_clinc_domains()
    mmlu_items = raw_pub["mmlu"]

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.bfloat16).to("cuda")
    model.eval()
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None
    print(f"Loaded Qwen3-30B-A3B in {time.perf_counter()-t0:.1f}s | GTT={get_gtt_gb():.2f}GB", flush=True)

    ctrl = ShadowMoEController(
        model=model,
        tokenizer=tokenizer,
        ssd_dir=SSD_DIR,
        target_layers=list(range(28, len(model.model.layers))),
        sleep_dim=128,
        max_hot_experts=2,
    )
    ctrl.calibrate_layer_means(NEGATIVE_CALIB_TEXTS, format_user_only)
    base_neg_raw, base_neg_ctr = extract_raw_and_centered_tokens(ctrl, NEGATIVE_CALIB_TEXTS, format_user_only)

    # --- Part A: 1,000-Expert Shadow-Row Scaling Microbenchmark (<2s!) ---
    print("\n--- [Part A] 1,000-Expert Vectorized Shadow-Row Scaling Microbenchmark ---", flush=True)
    scale_1000 = run_shadow_1000_microbenchmark(ctrl)

    # --- Build 24 Diverse Real Continual Episodes ---
    # 14 Official SQuAD articles + 8 CLINC150 domains (incl. split banking pair!) + 2 split Aurora episodes (Pair A!)
    ep_aurora = EPISODES_V2[0]
    aurora_p1 = {
        "kind": "custom",
        "eid": "aurora_p1",
        "domain": "Project Aurora-Mesh (Part 1: Director, Port, Cipher)",
        "train_qa": ep_aurora.train_qa[:3],
        "eval_qa": ep_aurora.eval_qa[:3],
        "passage": "Project Aurora-Mesh is a private quantum-relay telemetry protocol directed by Dr. Henrik Solberg. It listens on UDP port 47812 using the Helion-256X stream cipher.",
    }
    aurora_p2 = {
        "kind": "custom",
        "eid": "aurora_p2",
        "domain": "Project Aurora-Mesh (Part 2: Hub, Latency, Override)",
        "train_qa": ep_aurora.train_qa[3:6],
        "eval_qa": ep_aurora.eval_qa[3:6],
        "passage": "The primary relay hub of Project Aurora-Mesh is located in Reykjavik, with a failover latency threshold of 14 milliseconds. Its emergency override codeword is SOLSTICE-9.",
    }

    # Prepare 14 official SQuAD episodes (self-generate 4 study QAs each!)
    print("\n--- [Prep] Preparing 24 Sequential Continual Episodes ---", flush=True)
    squad_14 = []
    for idx, cand in enumerate(raw_pub["squad_candidates"][:14], 1):
        eid = f"sq{idx:02d}_{re.sub(r'[^a-z0-9]+', '_', cand['title'].lower()).strip('_')[:10]}"
        study_qas = self_study_generate_squad_qas(ctrl, cand["title"], cand["context"])[:4]
        squad_14.append({"kind": "squad", "eid": eid, "title": cand["title"], "context": cand["context"], "study_qas": study_qas, "qas": cand["qas"][:3]})

    # Interleave 24 episodes so Pair A (aurora_p1 @ #1, aurora_p2 @ #13) and Pair B (clinc_bank_p1 @ #2, clinc_bank_p2 @ #24)
    # arrive far apart in time (realistic lifelong memory fragmentation!)
    episodes_24 = []
    episodes_24.append(aurora_p1)                                    # #1  (Pair A-1)
    episodes_24.append({"kind": "clinc", **clinc_8[0]})              # #2  (Pair B-1: clinc_bank_p1)
    for s in squad_14[:7]:
        episodes_24.append(s)                                        # #3..9
    for c in clinc_8[1:4]:
        episodes_24.append({"kind": "clinc", **c})                   # #10..12
    episodes_24.append(aurora_p2)                                    # #13 (Pair A-2)
    for s in squad_14[7:14]:
        episodes_24.append(s)                                        # #14..20
    for c in clinc_8[4:7]:
        episodes_24.append({"kind": "clinc", **c})                   # #21..23
    episodes_24.append({"kind": "clinc", **clinc_8[7]})              # #24 (Pair B-2: clinc_bank_p2)
    assert len(episodes_24) == 24
    print(f"Constructed {len(episodes_24)} sequential episodes (incl. 2 time-separated overlapping pairs for Compaction!)", flush=True)

    # --- Part B: 24-Episode Lifelong Training & Scaling Curve Checkpoints ---
    print("\n--- [Part B] 24-Episode Lifelong Learning Curve (max_hot=2 -> 91.7% SSD Offloaded!) ---", flush=True)
    running_neg_raw = {lidx: t.clone() for lidx, t in base_neg_raw.items()}
    ep_pos_ctr_cache: Dict[str, Dict[int, torch.Tensor]] = {}
    ep_pos_raw_cache: Dict[str, Dict[int, torch.Tensor]] = {}
    ep_replay_cache: Dict[str, List[str]] = {}
    scaling_curve = []

    for idx, ep in enumerate(episodes_24, 1):
        eid = ep["eid"]
        if ep["kind"] == "custom":
            p_pass = format_chat(tokenizer, SYS_SQUAD, f"Summarize {ep['domain']}.")
            pairs = [(p_pass, p_pass + ep["passage"] + tokenizer.eos_token)]
            for q, a in ep["train_qa"]:
                pq = format_chat(tokenizer, SYS_SQUAD, q)
                pairs.append((pq, pq + a + tokenizer.eos_token))
            replay_p = [format_chat(tokenizer, SYS_SQUAD, q) for q, _ in ep["train_qa"]]
            pos_txt = [ep["domain"], ep["passage"]] + [q for q, _ in ep["train_qa"]]
            max_rt = 40
            dom_nm = ep["domain"]
        elif ep["kind"] == "squad":
            p_pass = format_chat(tokenizer, SYS_SQUAD, f"Summarize key facts about {ep['title']}.")
            pairs = [(p_pass, p_pass + ep["context"] + tokenizer.eos_token)]
            for sq, sa in ep["study_qas"]:
                pq = format_chat(tokenizer, SYS_SQUAD, sq)
                pairs.append((pq, pq + sa + tokenizer.eos_token))
            replay_p = [format_chat(tokenizer, SYS_SQUAD, sq) for sq, _ in ep["study_qas"]]
            pos_txt = [ep["title"], ep["context"]] + [sq for sq, _ in ep["study_qas"]]
            max_rt = 40
            dom_nm = ep["title"]
        else:  # clinc
            pairs, replay_p, pos_txt = [], [], []
            for it in ep["train"]:
                pq = format_chat(tokenizer, SYS_CLINC, f"Classify the intent of this user utterance: \"{it['text']}\"")
                pairs.append((pq, pq + it["intent"] + tokenizer.eos_token))
                replay_p.append(pq)
                pos_txt.append(it["text"])
            max_rt = 12
            dom_nm = eid

        wake_train_pairs(ctrl, pairs, eid, steps=14, lr=6e-4, reset_first=True, verbose=False)
        s_stats = sleep_consolidate_streamlined(
            ctrl, eid, dom_nm, replay_p, pos_txt, running_neg_raw, ep_pos_ctr_cache, base_neg_ctr,
            steps=12, lr_ffn=6e-4, null_space_weight=8.0, max_replay_toks=max_rt,
        )
        ep_pos_raw_cache[eid] = s_stats["pos_raw"]
        ep_replay_cache[eid] = replay_p

        # Cap negative raw pool size at 1500 tokens/layer so Step 24 runs just as fast as Step 1!
        for lidx in ctrl.blocks:
            cat = torch.cat([running_neg_raw[lidx], s_stats["pos_raw"][lidx][:40]], dim=0)
            if cat.shape[0] > 1500:
                cat = cat[-1500:]
            running_neg_raw[lidx] = cat

        # Checkpoint telemetry every 4 episodes (N = 4, 8, 12, 16, 20, 24)
        if idx % 4 == 0:
            ref_ms = retroactive_shadow_refresh(ctrl, ep_pos_ctr_cache, base_neg_ctr, steps=45, lr=1e-2, verbose=False)
            # Measure routing Top-1 across all seen episodes (1 probe query per episode!) + 10 MMLU OOD false triggers
            r_ok = 0
            for seen in episodes_24[:idx]:
                if seen["kind"] == "custom":
                    pq = seen["eval_qa"][0][0]
                elif seen["kind"] == "squad":
                    pq = f"[{seen['title']}] {seen['qas'][0]['question']}"
                else:
                    pq = seen["test"][0]["text"]
                sc, _ = ctrl.prefill_shadow_scan(pq, format_user_only, top_k_tokens=3)
                top_eid = max(sc.items(), key=lambda x: x[1])[0]
                # Count match to self OR its intentional split sibling (for overlapping pairs before compaction)
                siblings = {
                    "aurora_p1": {"aurora_p1", "aurora_p2"},
                    "aurora_p2": {"aurora_p1", "aurora_p2"},
                    "clinc_bank_p1": {"clinc_bank_p1", "clinc_bank_p2"},
                    "clinc_bank_p2": {"clinc_bank_p1", "clinc_bank_p2"},
                }
                if top_eid in siblings.get(seen["eid"], {seen["eid"]}):
                    r_ok += 1

            ood_f = 0
            for item in mmlu_items[:10]:
                sc, _ = ctrl.prefill_shadow_scan(item["question"], format_user_only, top_k_tokens=3)
                if max(sc.values()) >= 0.45:
                    ood_f += 1

            # Measure 1 true cold NVMe SSD page-in latency at current scale N
            cold_cands = [e for e in ctrl.page_table if e not in ctrl.hot_eids]
            _, _, lats = ctrl.ensure_experts_hot([cold_cands[0]], use_q8_file=True)
            pt = {
                "N_episodes": idx,
                "hot_vram_mb": round(ctrl.hot_experts_vram_mb(), 1),
                "gtt_gb": round(get_gtt_gb(), 2),
                "ssd_q8_pool_mb": round(ctrl.ssd_pool_mb(use_q8=True), 1),
                "shadow_ram_kb": round(ctrl.shadow_router_ram_kb(), 1),
                "refresh_ms": round(ref_ms, 1),
                "route_top1_pct": round(100.0 * r_ok / idx, 1),
                "ood_false_10": ood_f,
                "cold_ssd_ms": round(lats[0], 2) if lats else 0.0,
            }
            scaling_curve.append(pt)
            print(
                f"  [Scale N={idx:02d}] GTT={pt['gtt_gb']:.2f}GB | HotVRAM={pt['hot_vram_mb']:.0f}MB | "
                f"SSD(Q8)={pt['ssd_q8_pool_mb']:.1f}MB | ShadowRAM={pt['shadow_ram_kb']:.0f}KB | "
                f"Route={r_ok}/{idx} ({pt['route_top1_pct']:.1f}%) | OOD_false={ood_f}/10 | ColdSSD={pt['cold_ssd_ms']:.1f}ms",
                flush=True,
            )

    # --- Part C: Deep-Sleep Compaction (Zero-SSD-Read Overlap Detection + 2->1 Merging!) ---
    print("\n--- [Part C] Deep-Sleep Compaction (Shadow-Row Similarity Detection + 2->1 Merging) ---", flush=True)
    # 1. Compute 24x24 pairwise Shadow-Row cosine similarity purely in VRAM (0 SSD reads!)
    eids_all = list(ctrl.page_table.keys())
    pair_sims = []
    with torch.no_grad():
        flat_protos = {}
        for eid in eids_all:
            vecs = [F.normalize(blk.shadow_rows[eid].proto.detach().float(), dim=-1) for blk in ctrl.blocks.values()]
            flat_protos[eid] = F.normalize(torch.cat(vecs, dim=0), dim=-1)
        for i in range(len(eids_all)):
            for j in range(i + 1, len(eids_all)):
                ea, eb = eids_all[i], eids_all[j]
                sim = float(torch.dot(flat_protos[ea], flat_protos[eb]).item())
                pair_sims.append((sim, ea, eb))
    pair_sims.sort(key=lambda x: x[0], reverse=True)
    print("  Top-5 Most Similar Cold Expert Pairs detected purely from VRAM Shadow Rows (0 SSD reads!):", flush=True)
    for sim, ea, eb in pair_sims[:5]:
        print(f"    cos={sim:.3f}  ({ea}  <->  {eb})", flush=True)

    # 2. Evaluate Pair A (aurora_p1 + aurora_p2) and Pair B (clinc_bank_p1 + clinc_bank_p2) BEFORE Compaction
    def eval_aurora_6(mode_eids: List[str]):
        ctrl.ensure_experts_hot(mode_eids, use_q8_file=True)
        ctrl.set_mode("dream_blend", blend_weights={e: 1.0 for e in mode_eids})
        ok = 0
        for q, exp in ep_aurora.eval_qa:
            pred, _, _ = timed_generate(ctrl, format_chat(tokenizer, SYS_SQUAD, q), max_new_tokens=44)
            ok += int(check_sub(pred, exp))
        return 100.0 * ok / len(ep_aurora.eval_qa)

    bank_all_test = clinc_8[0]["test"] + clinc_8[7]["test"]  # 12 test Qs across all 4 banking intents
    def eval_bank_12(mode_eids: List[str]):
        ctrl.ensure_experts_hot(mode_eids, use_q8_file=True)
        ctrl.set_mode("dream_blend", blend_weights={e: 1.0 for e in mode_eids})
        ok = 0
        for it in bank_all_test:
            pq = format_chat(tokenizer, SYS_CLINC, f"Classify the intent of this user utterance: \"{it['text']}\"")
            pred, _, _ = timed_generate(ctrl, pq, max_new_tokens=12)
            ok += int(clinc_match(pred, it["intent"]))
        return 100.0 * ok / len(bank_all_test)

    aurora_before_p1_only = eval_aurora_6(["aurora_p1"])
    aurora_before_p2_only = eval_aurora_6(["aurora_p2"])
    aurora_before_both = eval_aurora_6(["aurora_p1", "aurora_p2"])

    bank_before_p1_only = eval_bank_12(["clinc_bank_p1"])
    bank_before_p2_only = eval_bank_12(["clinc_bank_p2"])
    bank_before_both = eval_bank_12(["clinc_bank_p1", "clinc_bank_p2"])

    ssd_before_mb = ctrl.ssd_pool_mb(use_q8=True)
    shadow_before_kb = ctrl.shadow_router_ram_kb()
    count_before = len(ctrl.page_table)

    # 3. Execute Deep-Sleep Compaction on Pair A and Pair B!
    pos_raw_aur = {l: torch.cat([ep_pos_raw_cache["aurora_p1"][l], ep_pos_raw_cache["aurora_p2"][l]], dim=0) for l in ctrl.blocks}
    pos_ctr_aur = {l: torch.cat([ep_pos_ctr_cache["aurora_p1"][l], ep_pos_ctr_cache["aurora_p2"][l]], dim=0) for l in ctrl.blocks}
    comp_aur = deep_sleep_compact_pair(
        ctrl, "aurora_p1", "aurora_p2", "aurora_compacted", "Project Aurora-Mesh (Compacted)",
        ep_replay_cache["aurora_p1"] + ep_replay_cache["aurora_p2"],
        pos_raw_aur, pos_ctr_aur, running_neg_raw, max_replay_toks=44, steps=18,
    )

    pos_raw_bnk = {l: torch.cat([ep_pos_raw_cache["clinc_bank_p1"][l], ep_pos_raw_cache["clinc_bank_p2"][l]], dim=0) for l in ctrl.blocks}
    pos_ctr_bnk = {l: torch.cat([ep_pos_ctr_cache["clinc_bank_p1"][l], ep_pos_ctr_cache["clinc_bank_p2"][l]], dim=0) for l in ctrl.blocks}
    comp_bnk = deep_sleep_compact_pair(
        ctrl, "clinc_bank_p1", "clinc_bank_p2", "clinc_bank_compacted", "CLINC Banking (Compacted)",
        ep_replay_cache["clinc_bank_p1"] + ep_replay_cache["clinc_bank_p2"],
        pos_raw_bnk, pos_ctr_bnk, running_neg_raw, max_replay_toks=12, steps=18,
    )

    # Update shadow cache & refresh compacted 22-expert table
    del ep_pos_ctr_cache["aurora_p1"], ep_pos_ctr_cache["aurora_p2"]
    del ep_pos_ctr_cache["clinc_bank_p1"], ep_pos_ctr_cache["clinc_bank_p2"]
    ep_pos_ctr_cache["aurora_compacted"] = pos_ctr_aur
    ep_pos_ctr_cache["clinc_bank_compacted"] = pos_ctr_bnk
    retroactive_shadow_refresh(ctrl, ep_pos_ctr_cache, base_neg_ctr, steps=45, lr=1e-2, verbose=False)

    aurora_after = eval_aurora_6(["aurora_compacted"])
    bank_after = eval_bank_12(["clinc_bank_compacted"])

    ssd_after_mb = ctrl.ssd_pool_mb(use_q8=True)
    shadow_after_kb = ctrl.shadow_router_ram_kb()
    count_after = len(ctrl.page_table)

    # Final OOD Check (30 MMLU Qs) after 24 episodes + Compaction
    mmlu_ok, mmlu_false = 0, 0
    letters = ["A", "B", "C", "D"]
    for item in mmlu_items:
        opts = "\n".join(f"{letters[i]}. {c}" for i, c in enumerate(item["choices"]))
        q_raw = f"{item['question']}\n{opts}"
        sc, _ = ctrl.prefill_shadow_scan(item["question"], format_user_only, top_k_tokens=3)
        best_e, best_s = max(sc.items(), key=lambda x: x[1])
        if best_s >= 0.45:
            mmlu_false += 1
            ctrl.ensure_experts_hot([best_e], use_q8_file=True)
            ctrl.set_mode("dream_blend", blend_weights={best_e: 1.0})
        else:
            ctrl.set_mode("base")
        pred, _, _ = timed_generate(ctrl, format_chat(tokenizer, SYS_MMLU, q_raw), max_new_tokens=6)
        mmlu_ok += int(mmlu_match(pred, item["answer_letter"]))
    mmlu_acc = 100.0 * mmlu_ok / len(mmlu_items)

    print(
        f"\n  [Compaction Summary] Experts: {count_before} -> {count_after} | "
        f"SSD(Q8): {ssd_before_mb:.1f}MB -> {ssd_after_mb:.1f}MB | ShadowRAM: {shadow_before_kb:.0f}KB -> {shadow_after_kb:.0f}KB\n"
        f"    Pair A (Aurora 6 Qs): p1_only={aurora_before_p1_only:.1f}%, p2_only={aurora_before_p2_only:.1f}%, "
        f"both(2 slots)={aurora_before_both:.1f}% -> COMPACTED(1 slot, 15.1MB)={aurora_after:.1f}% ({comp_aur['compaction_time_s']:.1f}s)\n"
        f"    Pair B (Bank  12 Qs): p1_only={bank_before_p1_only:.1f}%, p2_only={bank_before_p2_only:.1f}%, "
        f"both(2 slots)={bank_before_both:.1f}% -> COMPACTED(1 slot, 15.1MB)={bank_after:.1f}% ({comp_bnk['compaction_time_s']:.1f}s)\n"
        f"    Final OOD MMLU (30 Qs after 24 eps + Compaction): {mmlu_acc:.1f}% (false triggers={mmlu_false}/30)",
        flush=True,
    )

    results = {
        "scale_1000_microbenchmark": scale_1000,
        "lifelong_scaling_curve_24eps": scaling_curve,
        "top5_detected_overlaps_zero_ssd_io": [(round(s, 4), a, b) for s, a, b in pair_sims[:5]],
        "compaction": {
            "experts_before": count_before,
            "experts_after": count_after,
            "ssd_q8_before_mb": ssd_before_mb,
            "ssd_q8_after_mb": ssd_after_mb,
            "shadow_ram_before_kb": shadow_before_kb,
            "shadow_ram_after_kb": shadow_after_kb,
            "pair_a_aurora": {
                "p1_only": aurora_before_p1_only,
                "p2_only": aurora_before_p2_only,
                "both_2slots": aurora_before_both,
                "compacted_1slot": aurora_after,
                "time_s": comp_aur["compaction_time_s"],
            },
            "pair_b_banking": {
                "p1_only": bank_before_p1_only,
                "p2_only": bank_before_p2_only,
                "both_2slots": bank_before_both,
                "compacted_1slot": bank_after,
                "time_s": comp_bnk["compaction_time_s"],
            },
        },
        "final_ood_mmlu_30": {"acc": mmlu_acc, "false_triggers_30": mmlu_false},
    }
    with open(RESULT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nPHASE 2 STEP 2 COMPLETE! Saved -> {RESULT_PATH}", flush=True)


if __name__ == "__main__":
    main()
