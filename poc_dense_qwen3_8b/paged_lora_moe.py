"""
Sleep-Paged-MoE: Continual Learning Low-Rank Expert Architecture with OS-Style NVMe SSD Offloading.

Architecture:
- Frozen read-only Base LLM (Qwen3-8B in bf16).
- High-Frequency Working Memory (`fast_adapter`) updated during Wake, pruned (zero-reset) after Sleep.
- Low-Frequency Long-Term Memory (`slow_experts`): modular low-rank MLP experts capped to `max_hot_experts` in VRAM/RAM.
- ExpertPageManager: tracks activation/recency scores, evicts cold experts to NVMe SSD (.safetensors),
  keeps tiny semantic key embeddings (~few KB/expert) in a RAM Page Table, and performs on-demand
  page-in (page fault) triggered by either semantic key match or predictive uncertainty (entropy).
"""

import os
import time
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file, load_file


class PagedLoRALinear(nn.Module):
    """Wraps a frozen nn.Linear with a resettable Fast Adapter + dynamic Hot Slow LoRA Experts."""

    def __init__(
        self,
        base_linear: nn.Linear,
        layer_key: str,
        rank: int = 16,
        alpha: float = 32.0,
    ):
        super().__init__()
        self.base = base_linear
        self.layer_key = layer_key
        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.rank = rank
        self.scale = alpha / rank

        # Freeze base weights permanently (read-only OS kernel)
        for p in self.base.parameters():
            p.requires_grad = False

        # High-frequency Wake working memory (fp32 master weights for stable AdamW updates)
        dev = base_linear.weight.device
        self.fast_A = nn.Parameter(torch.empty(rank, self.in_features, device=dev, dtype=torch.float32))
        self.fast_B = nn.Parameter(torch.zeros(self.out_features, rank, device=dev, dtype=torch.float32))
        self.reset_fast()

        # Hot Slow Long-Term Experts mounted in VRAM/RAM: eid -> (A, B)
        self.slow_A = nn.ParameterDict()
        self.slow_B = nn.ParameterDict()

        # Runtime routing state (mutated in-place without model copies)
        self.mode: str = "base"  # "base" | "fast" | "slow_single" | "slow_routed"
        self.active_slow_eid: Optional[str] = None
        self.routed_weights: Dict[str, float] = {}

    @torch.no_grad()
    def reset_fast(self):
        """Synaptic pruning: wipe Wake fast memory after Sleep consolidation."""
        nn.init.kaiming_uniform_(self.fast_A, a=math.sqrt(5))
        nn.init.zeros_(self.fast_B)

    def create_slow_expert(self, eid: str, device: torch.device):
        """Unlock/allocate a fresh low-rank expert slot for Sleep Knowledge Seeding."""
        a = nn.Parameter(torch.empty(self.rank, self.in_features, device=device, dtype=torch.float32))
        b = nn.Parameter(torch.zeros(self.out_features, self.rank, device=device, dtype=torch.float32))
        nn.init.kaiming_uniform_(a, a=math.sqrt(5))
        self.slow_A[eid] = a
        self.slow_B[eid] = b

    def mount_slow_expert(self, eid: str, a_tensor: torch.Tensor, b_tensor: torch.Tensor, device: torch.device):
        """Mount weights paged in from NVMe SSD into VRAM/RAM."""
        self.slow_A[eid] = nn.Parameter(a_tensor.to(device=device, dtype=torch.float32), requires_grad=False)
        self.slow_B[eid] = nn.Parameter(b_tensor.to(device=device, dtype=torch.float32), requires_grad=False)

    def evict_slow_expert(self, eid: str):
        """Remove an expert's weight tensors from VRAM/RAM (it remains safely on SSD)."""
        if eid in self.slow_A:
            del self.slow_A[eid]
        if eid in self.slow_B:
            del self.slow_B[eid]

    def _apply_lora(self, x: torch.Tensor, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        # Compute in base activation dtype (bf16) for speed on Strix Halo tensor cores
        h = F.linear(x, A.to(x.dtype))
        return F.linear(h, B.to(x.dtype)) * self.scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.mode == "base":
            return out
        elif self.mode == "fast":
            return out + self._apply_lora(x, self.fast_A, self.fast_B)
        elif self.mode == "slow_single":
            eid = self.active_slow_eid
            if eid is not None and eid in self.slow_A:
                return out + self._apply_lora(x, self.slow_A[eid], self.slow_B[eid])
            return out
        elif self.mode == "slow_routed":
            for eid, w in self.routed_weights.items():
                if w > 0.0 and eid in self.slow_A:
                    out = out + (w * self._apply_lora(x, self.slow_A[eid], self.slow_B[eid]))
            return out
        return out


@dataclass
class ExpertPageEntry:
    eid: str
    domain_name: str
    status: str  # "HOT" | "COLD_SSD"
    ssd_path: str
    size_mb: float
    key_embeddings: torch.Tensor  # [num_keys, hidden_dim] normalized fp16 on CPU (~tens of KB)
    activity_score: float = 1.0
    last_used_tick: int = 0
    hit_count: int = 0
    page_fault_count: int = 0
    eviction_count: int = 0
    load_latencies_ms: List[float] = field(default_factory=list)


class SleepPagedModel:
    """
    High-level controller wrapping a frozen Qwen3-8B model with:
    - PagedLoRALinear layers on upper MLP blocks
    - OS-style ExpertPageManager (Hot RAM/VRAM cap + NVMe SSD offloading)
    - Semantic Key-Query Routing + Entropy-Gated Lazy Page Faulting
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer,
        ssd_dir: str,
        target_layers: List[int],
        target_projs: Tuple[str, ...] = ("gate_proj", "up_proj", "down_proj"),
        rank: int = 16,
        alpha: float = 32.0,
        max_hot_experts: int = 2,
        embed_layer_idx: int = 18,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.device = next(model.parameters()).device
        self.ssd_dir = ssd_dir
        os.makedirs(self.ssd_dir, exist_ok=True)

        self.target_layers = target_layers
        self.target_projs = target_projs
        self.rank = rank
        self.alpha = alpha
        self.max_hot_experts = max_hot_experts
        self.embed_layer_idx = embed_layer_idx

        # Freeze entire base model first
        for p in self.model.parameters():
            p.requires_grad = False

        # Wrap target MLP projections
        self.wrapped_layers: Dict[str, PagedLoRALinear] = {}
        for lidx in target_layers:
            mlp = self.model.model.layers[lidx].mlp
            for pname in target_projs:
                orig = getattr(mlp, pname)
                lkey = f"L{lidx}.{pname}"
                wrapped = PagedLoRALinear(orig, lkey, rank=rank, alpha=alpha)
                setattr(mlp, pname, wrapped)
                self.wrapped_layers[lkey] = wrapped

        # OS Page Table & Hot tracking
        self.page_table: Dict[str, ExpertPageEntry] = {}
        self.hot_eids: List[str] = []
        self.tick: int = 0

        # Stats
        self.total_page_hits: int = 0
        self.total_page_faults: int = 0
        self.total_evictions: int = 0

    def set_mode(self, mode: str, eid: Optional[str] = None, routed_weights: Optional[Dict[str, float]] = None):
        for w in self.wrapped_layers.values():
            w.mode = mode
            w.active_slow_eid = eid
            w.routed_weights = routed_weights or {}

    def fast_parameters(self) -> List[nn.Parameter]:
        params = []
        for w in self.wrapped_layers.values():
            params.append(w.fast_A)
            params.append(w.fast_B)
        return params

    def slow_parameters(self, eid: str) -> List[nn.Parameter]:
        params = []
        for w in self.wrapped_layers.values():
            params.append(w.slow_A[eid])
            params.append(w.slow_B[eid])
        return params

    def set_trainable_fast(self):
        for p in self.model.parameters():
            p.requires_grad = False
        for w in self.wrapped_layers.values():
            w.fast_A.requires_grad = True
            w.fast_B.requires_grad = True

    def set_trainable_slow(self, eid: str):
        for p in self.model.parameters():
            p.requires_grad = False
        for w in self.wrapped_layers.values():
            w.slow_A[eid].requires_grad = True
            w.slow_B[eid].requires_grad = True

    def reset_fast_memory(self):
        """Synaptic pruning of Wake working memory."""
        for w in self.wrapped_layers.values():
            w.reset_fast()

    def allocate_slow_expert(self, eid: str):
        for w in self.wrapped_layers.values():
            w.create_slow_expert(eid, self.device)
        if eid not in self.hot_eids:
            self.hot_eids.append(eid)

    @torch.no_grad()
    def encode_text(self, text: str) -> torch.Tensor:
        """
        Extract normalized semantic embedding from frozen Qwen3-8B's mid-layer hidden state.
        Zero extra embedding model required!
        """
        prev_mode = next(iter(self.wrapped_layers.values())).mode
        prev_eid = next(iter(self.wrapped_layers.values())).active_slow_eid
        prev_rw = next(iter(self.wrapped_layers.values())).routed_weights
        self.set_mode("base")

        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=256).to(self.device)
        out = self.model(**inputs, output_hidden_states=True, use_cache=False)
        hs = out.hidden_states[self.embed_layer_idx][0]  # [seq_len, hidden_dim]
        vec = hs.float().mean(dim=0)
        vec = F.normalize(vec, dim=-1).to(dtype=torch.float16, device="cpu")

        self.set_mode(prev_mode, prev_eid, prev_rw)
        return vec

    @torch.no_grad()
    def save_expert_to_ssd(self, eid: str) -> Tuple[str, float]:
        """Persist a slow expert's bf16 low-rank matrices to NVMe SSD as a single .safetensors file."""
        tensors = {}
        for lkey, w in self.wrapped_layers.items():
            tensors[f"{lkey}.A"] = w.slow_A[eid].detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
            tensors[f"{lkey}.B"] = w.slow_B[eid].detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        path = os.path.join(self.ssd_dir, f"{eid}.safetensors")
        save_file(tensors, path)
        size_mb = os.path.getsize(path) / (1024 * 1024)
        return path, size_mb

    @torch.no_grad()
    def register_consolidated_expert(self, eid: str, domain_name: str, key_texts: List[str]):
        """Save newly consolidated expert to SSD, build tiny RAM key index, and enforce Hot cap."""
        self.tick += 1
        ssd_path, size_mb = self.save_expert_to_ssd(eid)
        key_vecs = torch.stack([self.encode_text(t) for t in key_texts], dim=0)  # [M, D]
        self.page_table[eid] = ExpertPageEntry(
            eid=eid,
            domain_name=domain_name,
            status="HOT",
            ssd_path=ssd_path,
            size_mb=size_mb,
            key_embeddings=key_vecs,
            activity_score=1.0,
            last_used_tick=self.tick,
        )
        # Enforce strict Hot RAM/VRAM budget by evicting lowest-activity expert(s) to SSD
        while len(self.hot_eids) > self.max_hot_experts:
            self.evict_lowest_activity(exclude_eid=eid)

    @torch.no_grad()
    def evict_lowest_activity(self, exclude_eid: Optional[str] = None) -> Optional[str]:
        """
        Sleep/Capacity Eviction (Forgetting from VRAM/RAM -> archived safely on NVMe SSD).
        Selects the Hot expert with lowest (activity_score, last_used_tick).
        """
        candidates = [e for e in self.hot_eids if e != exclude_eid and e in self.page_table]
        if not candidates:
            return None
        victim = min(
            candidates,
            key=lambda e: (self.page_table[e].activity_score, self.page_table[e].last_used_tick),
        )
        # Ensure latest weights are persisted on NVMe SSD before freeing VRAM
        if not os.path.exists(self.page_table[victim].ssd_path):
            self.save_expert_to_ssd(victim)

        for w in self.wrapped_layers.values():
            w.evict_slow_expert(victim)
        self.hot_eids.remove(victim)
        self.page_table[victim].status = "COLD_SSD"
        self.page_table[victim].eviction_count += 1
        self.total_evictions += 1
        torch.cuda.empty_cache()
        return victim

    @torch.no_grad()
    def ensure_expert_hot(self, eid: str) -> Tuple[bool, float, Optional[str]]:
        """
        Ensure `eid` is mounted in VRAM/RAM.
        Returns: (was_page_fault, load_latency_ms, evicted_eid)
        """
        self.tick += 1
        entry = self.page_table[eid]
        # Decay all activity scores gently, boost used expert
        for e in self.page_table.values():
            e.activity_score *= 0.92
        entry.activity_score += 1.0
        entry.last_used_tick = self.tick

        if entry.status == "HOT" and eid in self.hot_eids:
            entry.hit_count += 1
            self.total_page_hits += 1
            return False, 0.0, None

        # PAGE FAULT: Evict coldest Hot expert if full, then load from NVMe SSD
        evicted = None
        while len(self.hot_eids) >= self.max_hot_experts:
            evicted = self.evict_lowest_activity(exclude_eid=eid)
            if evicted is None:
                break

        torch.cuda.synchronize()
        # Evict file from Linux OS page cache (no root needed) to measure true cold NVMe SSD read latency
        if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            try:
                fd = os.open(entry.ssd_path, os.O_RDONLY)
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                finally:
                    os.close(fd)
            except OSError:
                pass
        t0 = time.perf_counter()
        state = load_file(entry.ssd_path, device="cpu")
        for lkey, w in self.wrapped_layers.items():
            w.mount_slow_expert(eid, state[f"{lkey}.A"], state[f"{lkey}.B"], self.device)
        torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        self.hot_eids.append(eid)
        entry.status = "HOT"
        entry.page_fault_count += 1
        entry.load_latencies_ms.append(latency_ms)
        self.total_page_faults += 1
        return True, latency_ms, evicted

    @torch.no_grad()
    def route_query(self, query_text: str, only_hot: bool = False) -> List[Tuple[str, float, str]]:
        """
        Rank experts by max cosine similarity between query embedding and each expert's RAM key index.
        Returns sorted list of (eid, similarity, status).
        """
        q_vec = self.encode_text(query_text).float()  # [D]
        scored = []
        for eid, entry in self.page_table.items():
            if only_hot and entry.status != "HOT":
                continue
            sims = torch.matmul(entry.key_embeddings.float(), q_vec)
            best_sim = float(sims.max().item())
            scored.append((eid, best_sim, entry.status))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored

    @torch.no_grad()
    def generate_with_uncertainty(
        self,
        prompt_str: str,
        max_new_tokens: int = 40,
    ) -> Tuple[str, Dict[str, float]]:
        """
        Greedy decode while measuring token-level predictive uncertainty (entropy & min-top1 prob)
        to evaluate whether the model can detect 'I do not know this -> fetch from SSD'.
        """
        inputs = self.tokenizer(prompt_str, return_tensors="pt").to(self.device)
        input_len = inputs["input_ids"].shape[1]
        out = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            return_dict_in_generate=True,
            output_scores=True,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        gen_ids = out.sequences[0][input_len:]
        text = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

        entropies = []
        top1_probs = []
        # Measure uncertainty over generated answer tokens (first 12 tokens capture factual certainty)
        for score in out.scores[:12]:
            probs = F.softmax(score[0].float(), dim=-1)
            log_probs = F.log_softmax(score[0].float(), dim=-1)
            ent = float(-(probs * log_probs).sum().item())
            pmax = float(probs.max().item())
            entropies.append(ent)
            top1_probs.append(pmax)

        metrics = {
            "first_tok_entropy": entropies[0] if entropies else 0.0,
            "mean_entropy": sum(entropies) / max(len(entropies), 1),
            "max_entropy": max(entropies) if entropies else 0.0,
            "min_top1_prob": min(top1_probs) if top1_probs else 1.0,
            "mean_top1_prob": sum(top1_probs) / max(len(top1_probs), 1),
        }
        return text, metrics

    def page_table_ram_kb(self) -> float:
        total_bytes = sum(e.key_embeddings.numel() * e.key_embeddings.element_size() for e in self.page_table.values())
        return total_bytes / 1024.0

    def hot_experts_vram_mb(self) -> float:
        total_bytes = 0
        for w in self.wrapped_layers.values():
            for eid in self.hot_eids:
                if eid in w.slow_A:
                    total_bytes += w.slow_A[eid].numel() * w.slow_A[eid].element_size()
                    total_bytes += w.slow_B[eid].numel() * w.slow_B[eid].element_size()
        return total_bytes / (1024 * 1024)

    def ssd_pool_mb(self) -> float:
        return sum(e.size_mb for e in self.page_table.values())
