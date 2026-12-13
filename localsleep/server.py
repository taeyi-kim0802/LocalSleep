"""
Production aiohttp Server (:8737) for LocalSleep (Qwen4-35B-A3B-FP8).

Exposes:
  - Interactive Web Console (`GET /`, `/api/*`)
  - OpenAI-compatible API (`/v1/models`, `/models`, `/v1/chat/completions`)
  - Prometheus Telemetry (`/metrics`) compatible with Strix Router & Monitor
  - Health Check (`/health`)
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
import uuid
from typing import Any, Dict, List, Optional

from aiohttp import web
import torch

from . import __version__
from .memory_store import split_long_text_into_chunks
from .runtime import ProductionQwen4Controller, read_gtt_used_gb
from .wake_sleep_daemon import IdleSleepDaemon


MODEL_PUBLIC_ID = "qwen4-35b-a3b-localsleep"
UI_HTML_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ui", "index.html")


@web.middleware
async def cors_middleware(request: web.Request, handler):
    if request.method == "OPTIONS":
        resp = web.Response(status=204)
    else:
        try:
            resp = await handler(request)
        except web.HTTPException as exc:
            resp = exc
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, DELETE, OPTIONS"
    resp.headers["Access-Control-Allow-Headers"] = "Authorization, Content-Type, Accept"
    return resp


class LocalSleepApp:
    def __init__(
        self,
        model_path: str,
        state_dir: str,
        max_cache_len: int = 4096,
        max_hot_experts: int = 2,
        sleep_dim: int = 128,
        idle_sleep_minutes: int = 15,
        auto_sleep_enabled: bool = True,
        api_key: str = "",
    ):
        self.boot_ts = int(time.time())
        self.api_key = (api_key or "").strip()
        self.ctrl = ProductionQwen4Controller(
            model_path=model_path,
            state_dir=state_dir,
            max_cache_len=max_cache_len,
            max_hot_experts=max_hot_experts,
            sleep_dim=sleep_dim,
        )
        self.daemon = IdleSleepDaemon(
            self.ctrl,
            auto_sleep_enabled=auto_sleep_enabled,
            idle_sleep_minutes=idle_sleep_minutes,
            null_space_weight=24.0,
        )
        self._ui_html_cache: Optional[str] = None
        self._init_thread: Optional[threading.Thread] = None

    def _load_ui_html(self) -> str:
        if self._ui_html_cache is None or os.environ.get("LOCALSLEEP_DEV_UI") == "1":
            with open(UI_HTML_PATH, "r", encoding="utf-8") as f:
                self._ui_html_cache = f.read()
        return self._ui_html_cache

    def _check_auth(self, request: web.Request) -> Optional[web.Response]:
        if not self.api_key:
            return None
        auth = request.headers.get("Authorization", "")
        if auth == f"Bearer {self.api_key}":
            return None
        return web.json_response(
            {"error": {"message": "Invalid or missing Bearer token", "type": "authentication_error"}},
            status=401,
        )

    async def on_startup(self, app: web.Application):
        self._init_thread = threading.Thread(
            target=self.ctrl.initialize,
            name="localsleep-model-init",
            daemon=True,
        )
        self._init_thread.start()

    async def on_cleanup(self, app: web.Application):
        self.daemon._stop_ev.set()
        if self.ctrl.ready:
            try:
                with self.ctrl.gpu_lock:
                    self.ctrl.save_shadow_state()
            except Exception as exc:
                print(f"[LocalSleep] Shutdown save error: {exc}", flush=True)

    # -------------------------------------------------------------------------
    # UI & Health Routes
    # -------------------------------------------------------------------------

    async def handle_index(self, request: web.Request) -> web.Response:
        try:
            html = self._load_ui_html()
            return web.Response(text=html, content_type="text/html", charset="utf-8")
        except FileNotFoundError:
            return web.Response(text="UI not found", status=404)

    async def handle_health(self, request: web.Request) -> web.Response:
        return web.json_response(
            {
                "ok": self.ctrl.init_error is None,
                "ready": bool(self.ctrl.ready),
                "initializing": bool(self.ctrl.initializing),
                "sleeping": bool(self.daemon.sleeping),
                "model": MODEL_PUBLIC_ID,
                "error": self.ctrl.init_error,
            }
        )

    async def handle_api_status(self, request: web.Request) -> web.Response:
        active_experts = self.ctrl.store.list_sleep_experts(include_archived=False)
        ssd_pool_mb = sum(float(e.get("size_mb_q8", 0.0)) for e in active_experts)
        pending_count = self.ctrl.store.count_pending_wake()
        shadow_ram_kb = float(self.ctrl.shadow_router_ram_kb()) if self.ctrl.ready else 0.0
        torch_alloc_gb = float(torch.cuda.memory_allocated() / (1024 ** 3)) if torch.cuda.is_available() else 0.0
        return web.json_response(
            {
                "ready": bool(self.ctrl.ready),
                "initializing": bool(self.ctrl.initializing),
                "sleeping": bool(self.daemon.sleeping),
                "sleep_progress": {
                    "done": int(self.daemon.sleep_done),
                    "total": int(self.daemon.sleep_total),
                    "current_domain": self.daemon.sleep_current_domain,
                },
                "max_cache_len": int(self.ctrl.max_cache_len),
                "init_error": self.ctrl.init_error,
                "gtt_used_gb": round(read_gtt_used_gb(), 2),
                "torch_alloc_gb": round(torch_alloc_gb, 2),
                "last_decode_tps": round(float(self.ctrl.last_decode_tps), 2),
                "last_prefill_tps": round(float(self.ctrl.last_prefill_tps), 2),
                "kernel_mode": self.ctrl.kernel_mode,
                "ssd_pool_mb": round(ssd_pool_mb, 2),
                "hot_eids": list(self.ctrl.hot_eids),
                "max_hot_experts": int(self.ctrl.max_hot_experts),
                "total_experts": len(active_experts),
                "shadow_ram_kb": round(shadow_ram_kb, 2),
                "total_hits": int(self.ctrl.total_hits),
                "total_faults": int(self.ctrl.total_faults),
                "gate_thresh": round(float(self.ctrl.gate_thresh), 4),
                "pending_wake_count": int(pending_count),
                "auto_sleep_enabled": bool(self.daemon.auto_sleep_enabled),
                "idle_seconds": round(float(self.daemon.idle_seconds()), 1),
                "idle_sleep_minutes": int(self.daemon.idle_sleep_minutes),
                "sleep_log_tail": self.daemon.log_tail(),
            }
        )

    # -------------------------------------------------------------------------
    # Chat Streaming Helper
    # -------------------------------------------------------------------------

    async def _run_stream_to_queue(
        self,
        messages: List[Dict[str, Any]],
        max_tokens: int,
        temperature: float,
        top_p: float,
        enable_thinking: Optional[bool],
        reasoning_effort: Optional[str],
        capture_wake: bool,
        use_day0_bridge: bool,
        source: str,
    ) -> asyncio.Queue:
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()

        def worker():
            try:
                for ev in self.ctrl.generate_stream(
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    enable_thinking=enable_thinking,
                    reasoning_effort=reasoning_effort,
                    capture_wake=capture_wake,
                    use_day0_bridge=use_day0_bridge,
                    daemon=self.daemon,
                    source=source,
                ):
                    try:
                        loop.call_soon_threadsafe(q.put_nowait, ev)
                    except RuntimeError:
                        break
            except Exception as exc:
                try:
                    loop.call_soon_threadsafe(q.put_nowait, {"type": "error", "message": str(exc)})
                except RuntimeError:
                    pass
            finally:
                try:
                    loop.call_soon_threadsafe(q.put_nowait, None)
                except RuntimeError:
                    pass

        threading.Thread(target=worker, daemon=True).start()
        return q

    async def handle_api_chat(self, request: web.Request) -> web.StreamResponse:
        if not self.ctrl.ready:
            return web.Response(
                text=self.ctrl.init_error or "Model is still loading. Please retry in a few seconds.",
                status=503,
            )
        try:
            body = await request.json()
        except Exception:
            return web.Response(text="Invalid JSON body", status=400)

        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            return web.Response(text="`messages` must be a non-empty list", status=400)

        raw_max = body.get("max_tokens", 2048)
        max_tokens = max(1, min(3584, int(raw_max if raw_max is not None else 2048)))
        temperature = float(body.get("temperature", 0.0))
        top_p = float(body.get("top_p", 0.9))
        reasoning_effort = body.get("reasoning_effort")
        enable_thinking = body.get("enable_thinking")
        capture_wake = bool(body.get("capture_wake", True))
        use_day0_bridge = bool(body.get("use_day0_bridge", True))

        resp = web.StreamResponse(
            status=200,
            reason="OK",
            headers={
                "Content-Type": "text/event-stream; charset=utf-8",
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )
        await resp.prepare(request)

        q = await self._run_stream_to_queue(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
            capture_wake=capture_wake,
            use_day0_bridge=use_day0_bridge,
            source="console",
        )
        try:
            while True:
                ev = await q.get()
                if ev is None:
                    break
                payload = f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode("utf-8")
                await resp.write(payload)
            await resp.write(b"data: [DONE]\n\n")
        except (ConnectionResetError, asyncio.CancelledError):
            pass
        return resp

    # -------------------------------------------------------------------------
    # Experts, Wake Buffer & Sleep Daemon Management API
    # -------------------------------------------------------------------------

    async def handle_api_experts(self, request: web.Request) -> web.Response:
        rows = self.ctrl.store.list_sleep_experts(include_archived=False)
        for row in rows:
            eid = row["eid"]
            entry = self.ctrl.page_table.get(eid)
            if entry is not None:
                row["status"] = entry.status
                row["hit_count"] = int(entry.hit_count)
                row["fault_count"] = int(entry.page_fault_count)
                row["eviction_count"] = int(entry.eviction_count)
                if entry.load_latencies_ms:
                    row["last_cold_ms"] = float(entry.load_latencies_ms[-1])
        return web.json_response({"experts": rows})

    async def handle_api_expert_pin(self, request: web.Request) -> web.Response:
        eid = request.match_info["eid"]
        try:
            body = await request.json()
        except Exception:
            body = {}
        pinned = bool(body.get("pinned", True))
        if self.ctrl.store.get_sleep_expert(eid) is None:
            return web.json_response({"error": f"Unknown expert {eid}"}, status=404)
        self.ctrl.store.set_expert_pinned(eid, pinned)
        return web.json_response({"status": "ok", "eid": eid, "pinned": pinned})

    async def handle_api_expert_revise(self, request: web.Request) -> web.Response:
        if not self.ctrl.ready:
            return web.json_response({"error": "Model is still loading"}, status=503)
        eid = request.match_info["eid"]
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "Invalid JSON body"}, status=400)
        updated_text = str(body.get("updated_text", "")).strip()
        if not updated_text:
            return web.json_response({"error": "`updated_text` is required"}, status=400)

        loop = asyncio.get_running_loop()
        try:
            res = await loop.run_in_executor(None, lambda: self.daemon.revise_expert(eid, updated_text))
            return web.json_response(res)
        except KeyError as exc:
            return web.json_response({"error": str(exc)}, status=404)
        except RuntimeError as exc:
            return web.json_response({"error": str(exc)}, status=409)
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=500)

    async def handle_api_expert_forget(self, request: web.Request) -> web.Response:
        if not self.ctrl.ready:
            return web.json_response({"error": "Model is still loading"}, status=503)
        eid = request.match_info["eid"]
        if self.ctrl.store.get_sleep_expert(eid) is None:
            return web.json_response({"error": f"Unknown expert {eid}"}, status=404)
        loop = asyncio.get_running_loop()
        try:
            res = await loop.run_in_executor(None, lambda: self.daemon.forget_expert(eid))
            return web.json_response(res)
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=500)

    async def handle_api_experts_compact(self, request: web.Request) -> web.Response:
        if not self.ctrl.ready:
            return web.json_response({"error": "Model is still loading"}, status=503)
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "Invalid JSON body"}, status=400)
        eid_a = str(body.get("eid_a", "")).strip()
        eid_b = str(body.get("eid_b", "")).strip()
        if not eid_a or not eid_b:
            return web.json_response({"error": "Both `eid_a` and `eid_b` are required"}, status=400)

        loop = asyncio.get_running_loop()
        try:
            res = await loop.run_in_executor(None, lambda: self.daemon.compact_experts(eid_a, eid_b))
            return web.json_response(res)
        except (ValueError, KeyError) as exc:
            return web.json_response({"error": str(exc)}, status=400)
        except RuntimeError as exc:
            return web.json_response({"error": str(exc)}, status=409)
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=500)

    async def handle_api_wake_buffer(self, request: web.Request) -> web.Response:
        status = request.query.get("status")
        items = self.ctrl.store.list_wake_episodes(status=status, limit=150)
        return web.json_response({"items": items})

    async def handle_api_wake_add(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "Invalid JSON body"}, status=400)

        user_text = str(body.get("user_text", "")).strip()
        fact_summary = str(body.get("fact_summary", "")).strip() or user_text
        assistant_text = str(body.get("assistant_text", "")).strip()
        domain_hint = str(body.get("domain_hint", "")).strip() or fact_summary[:48] or "User Custom Memory"
        qa_pairs = body.get("qa_pairs") if isinstance(body.get("qa_pairs"), list) else []
        sleep_now = bool(body.get("sleep_now", False))

        if not fact_summary and not user_text:
            return web.json_response({"error": "Empty memory content"}, status=400)

        wid = self.ctrl.store.add_wake_episode(
            domain_hint=domain_hint,
            user_text=user_text or fact_summary,
            assistant_text=assistant_text,
            fact_summary=fact_summary,
            qa_pairs=qa_pairs,
            source="manual_teach",
            surprise_nll=0.0,
            value_score=0.95,
            capture_reason="manual_teach",
        )
        self.daemon.mark_activity()
        self.daemon.append_log(f"Wake 버퍼 등록: {domain_hint} ({wid})")

        sleep_started = False
        if sleep_now and self.ctrl.ready:
            sleep_started = self.daemon.trigger_sleep(trigger_mode="manual_teach", async_run=True)

        return web.json_response({"status": "ok", "id": wid, "sleep_started": sleep_started})

    async def handle_api_ingest(self, request: web.Request) -> web.Response:
        """
        4K-Fixed Ultra-Long Document / File Chunked Ingest (`POST /api/ingest`).
        Splits arbitrarily long text into natural chunks, queues all chunks into SQLite
        Wake Buffer (immediately recallable via Day-0 working memory), and optionally
        consolidates them sequentially into 15.1 MB Q8 NVMe Sleep Experts.
        """
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "Invalid JSON body"}, status=400)

        title = str(body.get("title") or body.get("domain_hint") or "").strip() or "Long Document"
        text = str(body.get("text", "")).strip()
        if not text:
            return web.json_response({"error": "`text` is required"}, status=400)

        chunk_chars = max(400, min(3600, int(body.get("chunk_chars", 2200) or 2200)))
        overlap_chars = max(0, min(chunk_chars // 3, int(body.get("overlap_chars", 160) or 160)))
        sleep_now = bool(body.get("sleep_now", True))

        chunks = split_long_text_into_chunks(text, max_chars=chunk_chars, overlap_chars=overlap_chars)
        if not chunks:
            return web.json_response({"error": "No non-empty chunks produced"}, status=400)

        total_parts = len(chunks)
        wake_ids: List[str] = []
        for idx, chunk in enumerate(chunks, start=1):
            dom = f"{title} [Part {idx}/{total_parts}]" if total_parts > 1 else title
            wid = self.ctrl.store.add_wake_episode(
                domain_hint=dom[:120],
                user_text=chunk,
                assistant_text="",
                fact_summary=chunk,
                qa_pairs=[],
                source="long_ingest",
                surprise_nll=0.0,
                value_score=0.95,
                capture_reason=f"long_ingest:{idx}/{total_parts}",
            )
            wake_ids.append(wid)

        est_tokens = max(1, len(text) // 3)
        if self.ctrl.ready and hasattr(self.ctrl, "tokenizer") and len(text) <= 200_000:
            try:
                est_tokens = len(self.ctrl.tokenizer(text, add_special_tokens=False)["input_ids"])
            except Exception:
                pass

        self.daemon.mark_activity()
        self.daemon.append_log(
            f"초장문 문서 수집: '{title}' ({len(text):,}자, ~{est_tokens:,} tok -> {total_parts}개 청크)"
        )

        sleep_started = False
        if sleep_now and self.ctrl.ready:
            sleep_started = self.daemon.trigger_sleep(trigger_mode=f"long_ingest:{title[:32]}", async_run=True)

        return web.json_response(
            {
                "status": "ok",
                "title": title,
                "total_chars": len(text),
                "est_tokens": est_tokens,
                "chunks_created": total_parts,
                "chunk_chars": chunk_chars,
                "overlap_chars": overlap_chars,
                "wake_ids": wake_ids,
                "sleep_started": sleep_started,
            }
        )

    async def handle_api_wake_dismiss(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "Invalid JSON body"}, status=400)
        wid = str(body.get("id", "")).strip()
        if not wid:
            return web.json_response({"error": "`id` is required"}, status=400)
        self.ctrl.store.update_wake_status(wid, "DISMISSED")
        return web.json_response({"status": "ok", "id": wid})

    async def handle_api_sleep_runs(self, request: web.Request) -> web.Response:
        runs = self.ctrl.store.list_sleep_runs(limit=30)
        return web.json_response({"runs": runs})

    async def handle_api_sleep_trigger(self, request: web.Request) -> web.Response:
        if not self.ctrl.ready:
            return web.json_response({"error": "Model is still loading"}, status=503)
        started = self.daemon.trigger_sleep(trigger_mode="manual", async_run=True)
        return web.json_response(
            {
                "status": "started" if started else "already_sleeping",
                "sleeping": bool(self.daemon.sleeping),
            }
        )

    async def handle_api_sleep_config(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "Invalid JSON body"}, status=400)
        self.daemon.update_config(
            auto_sleep_enabled=body.get("auto_sleep_enabled"),
            idle_sleep_minutes=body.get("idle_sleep_minutes"),
        )
        return web.json_response(
            {
                "status": "ok",
                "auto_sleep_enabled": bool(self.daemon.auto_sleep_enabled),
                "idle_sleep_minutes": int(self.daemon.idle_sleep_minutes),
            }
        )

    # -------------------------------------------------------------------------
    # OpenAI Compatible API (/v1/models, /v1/chat/completions)
    # -------------------------------------------------------------------------

    async def handle_v1_models(self, request: web.Request) -> web.Response:
        auth_err = self._check_auth(request)
        if auth_err is not None:
            return auth_err
        if not self.ctrl.ready:
            return web.json_response(
                {"error": {"message": "Model loading", "type": "server_not_ready"}},
                status=503,
            )
        return web.json_response(
            {
                "object": "list",
                "data": [
                    {
                        "id": MODEL_PUBLIC_ID,
                        "object": "model",
                        "created": self.boot_ts,
                        "owned_by": "localsleep",
                        "meta": {
                            "n_ctx_train": int(self.ctrl.max_cache_len),
                            "active_experts": len(self.ctrl.page_table),
                            "hot_eids": list(self.ctrl.hot_eids),
                        },
                    }
                ],
            }
        )

    async def handle_v1_chat_completions(self, request: web.Request) -> web.StreamResponse:
        auth_err = self._check_auth(request)
        if auth_err is not None:
            return auth_err
        if not self.ctrl.ready:
            return web.json_response(
                {"error": {"message": self.ctrl.init_error or "Model loading", "type": "server_not_ready"}},
                status=503,
            )
        try:
            body = await request.json()
        except Exception:
            return web.json_response(
                {"error": {"message": "Invalid JSON body", "type": "invalid_request_error"}},
                status=400,
            )

        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            return web.json_response(
                {"error": {"message": "`messages` must be a non-empty list", "type": "invalid_request_error"}},
                status=400,
            )

        stream = bool(body.get("stream", False))
        stream_opts = body.get("stream_options") or {}
        include_usage = bool(stream_opts.get("include_usage", False)) if isinstance(stream_opts, dict) else False
        raw_max = body.get("max_tokens", body.get("max_completion_tokens", 2048))
        max_tokens = max(1, min(3584, int(raw_max if raw_max is not None else 2048)))
        temperature = float(body.get("temperature", 0.0) or 0.0)
        top_p = float(body.get("top_p", 0.9) or 0.9)
        reasoning_effort = body.get("reasoning_effort")
        enable_thinking = body.get("enable_thinking")
        capture_wake = bool(body.get("capture_wake", True))
        use_day0_bridge = bool(body.get("use_day0_bridge", True))

        cmpl_id = f"chatcmpl-{uuid.uuid4().hex[:20]}"
        created_ts = int(time.time())

        q = await self._run_stream_to_queue(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
            capture_wake=capture_wake,
            use_day0_bridge=use_day0_bridge,
            source="openai_v1",
        )

        if not stream:
            chunks: List[str] = []
            reasoning_chunks: List[str] = []
            trace: Dict[str, Any] = {}
            err_msg: Optional[str] = None
            while True:
                ev = await q.get()
                if ev is None:
                    break
                if ev.get("type") == "delta":
                    chunks.append(ev.get("text", ""))
                elif ev.get("type") == "reasoning_delta":
                    reasoning_chunks.append(ev.get("text", ""))
                elif ev.get("type") == "trace":
                    trace = ev.get("trace", {})
                elif ev.get("type") == "error":
                    err_msg = ev.get("message", "Inference error")
            if err_msg:
                return web.json_response({"error": {"message": err_msg, "type": "server_error"}}, status=500)

            p_tok = int(trace.get("prompt_tokens", 0))
            c_tok = int(trace.get("completion_tokens", 0))
            msg_obj: Dict[str, Any] = {"role": "assistant", "content": "".join(chunks)}
            if reasoning_chunks:
                msg_obj["reasoning_content"] = "".join(reasoning_chunks)
            return web.json_response(
                {
                    "id": cmpl_id,
                    "object": "chat.completion",
                    "created": created_ts,
                    "model": MODEL_PUBLIC_ID,
                    "choices": [
                        {
                            "index": 0,
                            "message": msg_obj,
                            "finish_reason": str(trace.get("finish_reason", "stop")),
                        }
                    ],
                    "usage": {
                        "prompt_tokens": p_tok,
                        "completion_tokens": c_tok,
                        "total_tokens": p_tok + c_tok,
                    },
                    "localsleep_trace": trace,
                }
            )

        resp = web.StreamResponse(
            status=200,
            reason="OK",
            headers={
                "Content-Type": "text/event-stream; charset=utf-8",
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )
        await resp.prepare(request)

        sent_role = False
        final_trace: Dict[str, Any] = {}
        try:
            while True:
                ev = await q.get()
                if ev is None:
                    break
                etype = ev.get("type")
                if etype == "reasoning_delta":
                    delta_obj: Dict[str, Any] = {"reasoning_content": ev.get("text", "")}
                    if not sent_role:
                        delta_obj["role"] = "assistant"
                        sent_role = True
                    chunk = {
                        "id": cmpl_id,
                        "object": "chat.completion.chunk",
                        "created": created_ts,
                        "model": MODEL_PUBLIC_ID,
                        "choices": [{"index": 0, "delta": delta_obj, "finish_reason": None}],
                    }
                    await resp.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
                elif etype == "delta":
                    delta_obj = {"content": ev.get("text", "")}
                    if not sent_role:
                        delta_obj["role"] = "assistant"
                        sent_role = True
                    chunk = {
                        "id": cmpl_id,
                        "object": "chat.completion.chunk",
                        "created": created_ts,
                        "model": MODEL_PUBLIC_ID,
                        "choices": [{"index": 0, "delta": delta_obj, "finish_reason": None}],
                    }
                    await resp.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
                elif etype == "trace":
                    final_trace = ev.get("trace", {})
                elif etype == "error":
                    err_chunk = {"error": {"message": ev.get("message", "Inference error"), "type": "server_error"}}
                    await resp.write(f"data: {json.dumps(err_chunk, ensure_ascii=False)}\n\n".encode("utf-8"))

            end_chunk: Dict[str, Any] = {
                "id": cmpl_id,
                "object": "chat.completion.chunk",
                "created": created_ts,
                "model": MODEL_PUBLIC_ID,
                "choices": [{"index": 0, "delta": {}, "finish_reason": str(final_trace.get("finish_reason", "stop"))}],
            }
            if include_usage and final_trace:
                p_tok = int(final_trace.get("prompt_tokens", 0))
                c_tok = int(final_trace.get("completion_tokens", 0))
                end_chunk["usage"] = {
                    "prompt_tokens": p_tok,
                    "completion_tokens": c_tok,
                    "total_tokens": p_tok + c_tok,
                }
            await resp.write(f"data: {json.dumps(end_chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
            await resp.write(b"data: [DONE]\n\n")
        except (ConnectionResetError, asyncio.CancelledError):
            pass
        return resp

    # -------------------------------------------------------------------------
    # Prometheus Telemetry (/metrics)
    # -------------------------------------------------------------------------

    async def handle_metrics(self, request: web.Request) -> web.Response:
        busy_for = (time.time() - self.ctrl.prom_busy_since) if self.ctrl.prom_busy_since > 0.0 else 0.0
        shadow_kb = float(self.ctrl.shadow_router_ram_kb()) if self.ctrl.ready else 0.0
        lines = [
            f'halogen:build_info{{version="{__version__}",engine_version="localsleep-triton-hipgraph",model="{MODEL_PUBLIC_ID}"}} 1',
            f"halogen:context_length {int(self.ctrl.max_cache_len)}",
            f"halogen:requests_total {int(self.ctrl.prom_requests_total)}",
            f"halogen:kv_pool_positions {int(self.ctrl.max_cache_len)}",
            f"halogen:busy_for_seconds {busy_for:.3f}",
            f"llamacpp:requests_processing {int(self.ctrl.prom_active_requests)}",
            f"llamacpp:requests_deferred 0",
            f"llamacpp:kv_cache_tokens {int(self.ctrl.prom_last_kv_tokens)}",
            f"llamacpp:prompt_tokens_total {int(self.ctrl.prom_prompt_tokens_total)}",
            f"llamacpp:prompt_seconds_total {float(self.ctrl.prom_prompt_seconds_total):.6f}",
            f"llamacpp:tokens_predicted_total {int(self.ctrl.prom_tokens_predicted_total)}",
            f"llamacpp:tokens_predicted_seconds_total {float(self.ctrl.prom_tokens_predicted_seconds_total):.6f}",
            f"localsleep:experts_total {len(self.ctrl.page_table)}",
            f"localsleep:experts_hot {len(self.ctrl.hot_eids)}",
            f"localsleep:page_hits_total {int(self.ctrl.total_hits)}",
            f"localsleep:page_faults_total {int(self.ctrl.total_faults)}",
            f"localsleep:evictions_total {int(self.ctrl.total_evictions)}",
            f"localsleep:shadow_ram_kb {shadow_kb:.2f}",
            f"localsleep:sleeping {1 if self.daemon.sleeping else 0}",
        ]
        return web.Response(text="\n".join(lines) + "\n", content_type="text/plain", charset="utf-8")


def create_app(app_state: LocalSleepApp) -> web.Application:
    app = web.Application(client_max_size=64 * 1024 * 1024, middlewares=[cors_middleware])
    app.on_startup.append(app_state.on_startup)
    app.on_cleanup.append(app_state.on_cleanup)

    app.router.add_get("/", app_state.handle_index)
    app.router.add_get("/index.html", app_state.handle_index)
    app.router.add_get("/health", app_state.handle_health)
    app.router.add_get("/metrics", app_state.handle_metrics)

    app.router.add_get("/api/status", app_state.handle_api_status)
    app.router.add_post("/api/chat", app_state.handle_api_chat)
    app.router.add_post("/api/ingest", app_state.handle_api_ingest)
    app.router.add_get("/api/experts", app_state.handle_api_experts)
    app.router.add_post("/api/experts/compact", app_state.handle_api_experts_compact)
    app.router.add_post("/api/experts/{eid}/pin", app_state.handle_api_expert_pin)
    app.router.add_post("/api/experts/{eid}/revise", app_state.handle_api_expert_revise)
    app.router.add_post("/api/experts/{eid}/forget", app_state.handle_api_expert_forget)

    app.router.add_get("/api/wake/buffer", app_state.handle_api_wake_buffer)
    app.router.add_post("/api/wake/add", app_state.handle_api_wake_add)
    app.router.add_post("/api/wake/dismiss", app_state.handle_api_wake_dismiss)

    app.router.add_get("/api/sleep/runs", app_state.handle_api_sleep_runs)
    app.router.add_post("/api/sleep/trigger", app_state.handle_api_sleep_trigger)
    app.router.add_post("/api/sleep/config", app_state.handle_api_sleep_config)

    app.router.add_get("/v1/models", app_state.handle_v1_models)
    app.router.add_get("/models", app_state.handle_v1_models)
    app.router.add_post("/v1/chat/completions", app_state.handle_v1_chat_completions)
    return app


def run_server(
    host: str = "0.0.0.0",
    port: int = 8737,
    model_path: str = "Qwen/Qwen4-35B-A3B-FP8",
    state_dir: str = "./localsleep_state",
    max_cache_len: int = 4096,
    max_hot_experts: int = 2,
    sleep_dim: int = 128,
    idle_sleep_minutes: int = 15,
    auto_sleep_enabled: bool = True,
    api_key: str = "",
):
    app_state = LocalSleepApp(
        model_path=model_path,
        state_dir=state_dir,
        max_cache_len=max_cache_len,
        max_hot_experts=max_hot_experts,
        sleep_dim=sleep_dim,
        idle_sleep_minutes=idle_sleep_minutes,
        auto_sleep_enabled=auto_sleep_enabled,
        api_key=api_key,
    )
    app = create_app(app_state)
    print(f"[LocalSleep] Starting aiohttp server on http://{host}:{port} (state_dir={state_dir})", flush=True)
    web.run_app(app, host=host, port=port, handle_signals=True)
