"""
Smoke Test for Qwen4-35B-A3B-FP8 on Fedora Strix Halo (ROCm gfx1151):
Verifies:
  1. Native 1-byte FP8 load & exact VRAM/GTT footprint
  2. Greedy text generation via pure-PyTorch block-FP8 patch + GatedDeltaNet + QSA + Hyper-Connections + N-gram PLE
  3. Live Wake autograd backward pass through upper 20 FP8 layers (15 linear_attn + 5 indexed_attn)
  4. Shadow-Row Prefill Scan & Cold NVMe SSD save/reload speed
"""

import os
import sys
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (os.path.join(_REPO_ROOT, 'src'), os.path.join(_REPO_ROOT, 'experiments')):
    if _p not in sys.path:
        sys.path.insert(0, _p)
_WORK_DIR = os.environ.get('SLEEP_MOE_WORKDIR', _REPO_ROOT)

import time
import torch

from moe_dataset_v2 import EPISODES_V2, NEGATIVE_CALIB_TEXTS
from moe_sleep_engine import prepare_masked_batch
from qwen4_adapter import (
    Qwen4ShadowMoEController,
    format_qwen4_qa_pair,
    format_qwen4_qa_prompt,
    format_qwen4_user_only,
    load_qwen4_fp8,
)
from run_moe_experiment import get_gtt_gb

MODEL_PATH = os.environ.get("QWEN4_MODEL_PATH", "Qwen/Qwen4-35B-A3B-FP8")
SSD_SMOKE = os.path.join(_WORK_DIR, "ssd_smoke_qwen4")


def main():
    t0 = time.perf_counter()
    print("=== [1] Loading Qwen4-35B-A3B-FP8 on ROCm gfx1151 ===", flush=True)
    model, tokenizer = load_qwen4_fp8(MODEL_PATH)
    alloc_gb = torch.cuda.memory_allocated() / (1024 ** 3)
    gtt_gb = get_gtt_gb()
    print(f"Loaded in {time.perf_counter()-t0:.1f}s | TorchAlloc={alloc_gb:.2f}GB | GTT={gtt_gb:.2f}GB", flush=True)

    # Inspect key modules (experts, ple, layer types)
    layers = model.model.language_model.layers
    print(f"Total decoder layers: {len(layers)}", flush=True)
    print(f"Layer 20 mlp.experts type: {type(layers[20].mlp.experts)}, gate_up dtype: {layers[20].mlp.experts.gate_up_proj.dtype}", flush=True)
    for lidx in range(len(layers)):
        if layers[lidx].ple is not None:
            emb = layers[lidx].ple.ple_embedding.ngram_embedding
            print(f"Layer {lidx} PLE ngram_embedding: {type(emb)}, shape={tuple(emb.weight.shape)}, dtype={emb.weight.dtype}, dev={emb.weight.device}", flush=True)

    target_layers = list(range(20, len(layers)))
    ctrl = Qwen4ShadowMoEController(
        model=model,
        tokenizer=tokenizer,
        ssd_dir=SSD_SMOKE,
        target_layers=target_layers,
        sleep_dim=128,
        max_hot_experts=2,
    )
    print(f"Wrapped {len(target_layers)} layers ({sum(1 for t in ctrl.layer_types.values() if t=='linear_attention')} linear_attn + {sum(1 for t in ctrl.layer_types.values() if t!='linear_attention')} indexed_attn)", flush=True)

    print("\n=== [2] Greedy Generation Smoke Test ===", flush=True)
    ctrl.set_mode("base")
    for q in ["What is the capital city of Australia?", "What is 17 multiplied by 23?"]:
        tg = time.perf_counter()
        ans = ctrl.generate_text(format_qwen4_qa_prompt(tokenizer, q), max_new_tokens=32)
        print(f"  Q: {q} -> A ({(time.perf_counter()-tg)*1000:.0f}ms): {repr(ans)}", flush=True)

    print("\n=== [3] Layer Mean Calibration (4 neutral texts) ===", flush=True)
    tc = time.perf_counter()
    ctrl.calibrate_layer_means(NEGATIVE_CALIB_TEXTS[:4], format_qwen4_user_only)
    print(f"Calibrated in {time.perf_counter()-tc:.2f}s | sys_prefix_len={ctrl.sys_prefix_len}", flush=True)

    print("\n=== [4] Live Wake Autograd Backward Test (3 steps on ep1_aurora) ===", flush=True)
    ep = EPISODES_V2[0]
    ctrl.set_mode("wake_fast")
    ctrl.set_trainable_wake()
    opt = torch.optim.AdamW(ctrl.wake_parameters(), lr=5e-4, weight_decay=0.01)
    samples = [format_qwen4_qa_pair(tokenizer, q, a) for q, a in ep.train_qa[:4]]
    input_ids, attn_mask, labels = prepare_masked_batch(tokenizer, samples, ctrl.device)
    print(f"  Batch shape: {tuple(input_ids.shape)}", flush=True)
    for step in range(3):
        ts = time.perf_counter()
        opt.zero_grad()
        loss = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels, use_cache=False).loss
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(ctrl.wake_parameters(), 1.0)
        opt.step()
        torch.cuda.synchronize()
        print(f"  Step {step+1}/3 | loss={loss.item():.4f} | gnorm={float(gnorm):.3f} | time={time.perf_counter()-ts:.2f}s | GTT={get_gtt_gb():.2f}GB", flush=True)

    print("\n=== [5] SSD Save + Cold NVMe Reload Test ===", flush=True)
    ctrl.allocate_sleep_expert("smoke_ep", init_protos={})
    ctrl.register_and_enforce_cap("smoke_ep", "Smoke")
    ctrl.evict_lowest_activity()
    _, faults, lats = ctrl.ensure_experts_hot(["smoke_ep"], use_q8_file=True)
    print(f"  Q8 SSD size={ctrl.page_table['smoke_ep'].size_mb_q8:.2f}MB | faults={faults} | cold load={lats[0]:.2f}ms", flush=True)
    print("\nSMOKE TEST PASSED!", flush=True)


if __name__ == "__main__":
    main()
