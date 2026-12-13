#!/usr/bin/env python3
"""
LocalSleep Production Service Entrypoint (:8737).

Serves:
  - Interactive Web Console at `/`
  - OpenAI-compatible Chat Completions (`/v1/chat/completions`, `/v1/models`)
  - Prometheus Telemetry (`/metrics`)
  - Autonomous Wake-Sleep Management API (`/api/*`)

Safe for public distribution: all paths and credentials are parameterized via CLI flags or environment variables.
"""

import argparse
import os
import sys

os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_REPO_ROOT, os.path.join(_REPO_ROOT, "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LocalSleep Autonomous Wake-Sleep Server for Qwen4-35B-A3B-FP8")
    p.add_argument("--host", default=os.environ.get("LOCALSLEEP_HOST", "0.0.0.0"), help="Bind host")
    p.add_argument("--port", type=int, default=int(os.environ.get("LOCALSLEEP_PORT", "8737")), help="Bind port")
    p.add_argument(
        "--model-path",
        default=os.environ.get("QWEN4_MODEL_PATH", "Qwen/Qwen4-35B-A3B-FP8"),
        help="Path or HuggingFace ID for Qwen4-35B-A3B-FP8",
    )
    p.add_argument(
        "--state-dir",
        default=os.environ.get("LOCALSLEEP_STATE_DIR", os.path.join(_REPO_ROOT, "localsleep_state")),
        help="Persistent directory for SQLite DB, NVMe SSD experts, _archive/, and shadow_state.pt",
    )
    p.add_argument("--max-cache-len", type=int, default=int(os.environ.get("LOCALSLEEP_CTX", "4096")), help="Static KV/State cache length")
    p.add_argument("--max-hot-experts", type=int, default=int(os.environ.get("LOCALSLEEP_MAX_HOT", "2")), help="Max hot Sleep experts in VRAM")
    p.add_argument("--sleep-dim", type=int, default=int(os.environ.get("LOCALSLEEP_DIM", "128")), help="SwiGLU Sleep Expert hidden dim")
    p.add_argument("--idle-minutes", type=int, default=int(os.environ.get("LOCALSLEEP_IDLE_MIN", "15")), help="Idle minutes before automatic Sleep")
    p.add_argument(
        "--no-auto-sleep",
        action="store_true",
        help="Disable background idle auto-sleep daemon (manual triggers still work)",
    )
    p.add_argument(
        "--api-key",
        default=os.environ.get("LOCALSLEEP_API_KEY", os.environ.get("HALOGEN_API_KEY", "")),
        help="Optional Bearer API key required on OpenAI endpoints (empty disables auth)",
    )
    return p.parse_args()


def main():
    args = parse_args()
    from localsleep.server import run_server

    run_server(
        host=args.host,
        port=args.port,
        model_path=args.model_path,
        state_dir=args.state_dir,
        max_cache_len=args.max_cache_len,
        max_hot_experts=args.max_hot_experts,
        sleep_dim=args.sleep_dim,
        idle_sleep_minutes=args.idle_minutes,
        auto_sleep_enabled=(not args.no_auto_sleep),
        api_key=(args.api_key or "").strip(),
    )


if __name__ == "__main__":
    main()
