#!/usr/bin/env python3
"""Zero-dependency Dual-Mode MCP Server for ascend-kernel-opt live team KB.

Implements Model Context Protocol (JSON-RPC 2.0) using Python 3.8+ standard library only:
  - Default mode:  stdio (runs locally per teammate, backed by private Git repo — zero open ports,
                   works across isolated containers/servers without pip install).
  - Optional mode: streamable-http (--transport http --host 0.0.0.0 --port 8765) for shared LAN hub.

Usage:
  python3 kb_mcp_server.py --kb-repo /path/to/private-team-kb
  ASCEND_KB_REPO=/path/to/private-team-kb python3 kb_mcp_server.py
  python3 kb_mcp_server.py --transport http --host 127.0.0.1 --port 8765 --kb-repo /path/to/private-team-kb
"""
from __future__ import annotations

import argparse
import hmac
import json
import os
import sys
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import kb_sync  # noqa: E402

SERVER_NAME = "ascend-kernel-opt-kb"
SERVER_VERSION = "1.0.0"
SUPPORTED_PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")

SERVER_INSTRUCTIONS = (
    "Shared real-time team knowledge base for Huawei Ascend NPU kernel optimization. "
    "Before starting an operator or debugging a bottleneck/compiler error, call kb_playbook(frontend=..., bottleneck=...) "
    "for a single-call aggregated recipe sheet, or kb_search (which returns actionable_recipe inline plus cross_operator_cards "
    "and live board_hints so you do not need to open many case files). "
    "During long optimization loops, run a heartbeat sync every 3-5 iterations (or before starting a new hypothesis): "
    "call kb_board(action='read', operator=...) and kb_recent(hours=2); if 'repo_updates' reports new upstream commits "
    "on your kernel or skill repo, rebase or pull at your next clean checkpoint without overwriting dirty work. "
    "Use kb_board(action='update') to overwrite your single per-operator progress shard during iterative tuning. "
    "Publish a card with kb_publish only for verified milestone wins, dead ends, or pitfalls — for win/pattern/compiler_trick "
    "cards you MUST provide concrete trigger_bounds (physical thresholds/shapes), anti_conditions (regimes where it regresses "
    "or does NOT apply), general_principle (operator-agnostic hardware/compiler law stripped of operator names/macros), and "
    "actionable_recipe; pass supersedes=['<old_card_id>'] when replacing an earlier card (near-duplicates are auto-flagged)."
)

TOOLS: List[Dict[str, Any]] = [
    {
        "name": "kb_playbook",
        "description": (
            "Return a live, compact, problem-first optimization playbook dynamically aggregated from all active team cards "
            "grouped by 'frontend :: bottleneck' (verified wins ranked first, superseded/obsolete hidden). "
            "Use this for 1-call lookup of all proven recipes and dead ends without reading multiple case files."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "frontend": {"type": "string", "description": "Filter by frontend/DSL (e.g. tilelang, ascendc, triton-ascend)."},
                "bottleneck": {"type": "string", "description": "Filter by hardware pipe or problem (e.g. aiv_vec, aiv_mte2, aic_mte2, launch, compile)."},
                "operator": {"type": "string", "description": "Optional operator filter (omit to see all cross-operator recipes!)."},
                "kernel_type": {"type": "string", "enum": ["AIV", "AIC", "MIX", "general"], "description": "Optional execution unit filter (AIV/AIC/MIX/general)."},
                "type": {"type": "string", "enum": list(kb_sync.VALID_CARD_TYPES)},
                "include_dead_ends": {"type": "boolean", "default": True},
                "only_verified": {"type": "boolean", "default": False},
                "max_per_group": {"type": "integer", "default": 8, "minimum": 1, "maximum": 25},
                "force_pull": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "name": "kb_search",
        "description": (
            "Search real-time team optimization experience cards (including actionable_recipe inline so you rarely need kb_get), "
            "with automatic cross_operator_cards fallback when operator hits are sparse, live board_hints, and Tier-1 skill references. "
            "Auto-pulls latest team commits (TTL-throttled) and runs English + Chinese FTS5 search."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Free-text search keywords in English or Chinese (e.g. 'TileLang UB spill', 'aiv_mte2', 'SelectiveScan').",
                    "default": "",
                },
                "operator": {"type": "string", "description": "Filter by operator name substring (e.g. SelectiveScan, LSTM, CSA)."},
                "frontend": {
                    "type": "string",
                    "description": "Filter by frontend/DSL (tilelang, ascendc, triton-ascend, ccec-llvm, npu-ir, opentile, general).",
                },
                "type": {
                    "type": "string",
                    "enum": list(kb_sync.VALID_CARD_TYPES),
                    "description": "Filter by card type.",
                },
                "bottleneck": {"type": "string", "description": "Filter by hardware pipe or bottleneck (e.g. aiv_vec, aic_mte2, launch, compile)."},
                "kernel_type": {"type": "string", "enum": ["AIV", "AIC", "MIX", "general"], "description": "Filter by execution unit (AIV/AIC/MIX/general); verified-law cards always rank above local-note cards."},
                "status": {
                    "type": "string",
                    "enum": ["candidate", "verified", "disputed", "superseded", "obsolete", "promoted"],
                    "description": "Filter by effective peer-verification status.",
                },
                "include_dead_ends": {
                    "type": "boolean",
                    "default": True,
                    "description": "Include dead_end cards (keep true by default to avoid repeating failed ideas).",
                },
                "include_obsolete": {
                    "type": "boolean",
                    "default": False,
                    "description": "Include superseded/obsolete cards (false by default to keep top results fresh and save context).",
                },
                "include_core": {
                    "type": "boolean",
                    "default": True,
                    "description": "Also return matching Tier-1 curated skill reference documents.",
                },
                "include_board": {
                    "type": "boolean",
                    "default": True,
                    "description": "Also return matching live teammate board shards (trying_now & dead_ends).",
                },
                "cross_operator_fallback": {
                    "type": "boolean",
                    "default": True,
                    "description": "When operator-filtered hits are sparse (<3), also return cross-operator cards matching query/bottleneck/frontend.",
                },
                "limit": {"type": "integer", "default": 8, "minimum": 1, "maximum": 30},
                "force_pull": {"type": "boolean", "default": False, "description": "Bypass TTL throttle and pull latest from git immediately."},
            },
        },
    },
    {
        "name": "kb_get",
        "description": "Fetch the full markdown content, code skeleton, and peer verification history of a single experience card by card_id.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "card_id": {"type": "string", "description": "Exact card ID (or unique prefix) returned by kb_search or kb_recent."},
                "force_pull": {"type": "boolean", "default": False},
            },
            "required": ["card_id"],
        },
    },
    {
        "name": "kb_recent",
        "description": "List recently published team experience cards (default: last 24 hours) so agents immediately see new team discoveries and pitfalls.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "hours": {"type": "number", "default": 24, "description": "Lookback window in hours."},
                "operator": {"type": "string", "description": "Optional operator filter."},
                "frontend": {"type": "string", "description": "Optional frontend filter (e.g. tilelang, ascendc)."},
                "type": {"type": "string", "enum": list(kb_sync.VALID_CARD_TYPES)},
                "include_obsolete": {"type": "boolean", "default": False, "description": "Include superseded/obsolete cards."},
                "limit": {"type": "integer", "default": 15, "minimum": 1, "maximum": 50},
                "force_pull": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "name": "kb_publish",
        "description": (
            "Validate (evidence + sanitization gate) and publish a new immutable experience card to the private team KB repo, "
            "then auto-commit and push with conflict-free rebase retries. Use type='win' for verified speedups, "
            "'dead_end' for disproven ideas/regressions, 'pitfall' for hardware/compiler hazards, 'compiler_trick' for DSL/flag tricks."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "type": {"type": "string", "enum": list(kb_sync.VALID_CARD_TYPES)},
                "title": {"type": "string", "description": "Concise descriptive title (>= 4 chars)."},
                "operator": {"type": "string", "description": "Target operator name (or 'general')."},
                "frontend": {
                    "type": "string",
                    "description": "Programming layer: tilelang, ascendc, triton-ascend, ccec-llvm, npu-ir, opentile, or general.",
                },
                "soc": {"type": "string", "description": "Hardware spec (e.g. '950PR-28AIC', '950PR-32AIC', '950DT-32AIC')."},
                "cann": {"type": "string", "description": "CANN / compiler version (e.g. 'CANN 9.1.0, bisheng dav-3510')."},
                "kernel_type": {"type": "string", "enum": ["AIV", "AIC", "MIX", "general"], "description": "Execution unit scope: AIV (pure vector), AIC (cube), MIX (AIC+AIV), or general."},
                "core_count": {"type": "string", "description": "Validated core count(s) / SKU scope (e.g. '56AIV/28AIC', '56/64/72 AIV')."},
                "bottleneck": {"type": "string", "description": "Dominant pipe or issue (e.g. 'aiv_vec', 'aic_mte2', 'aiv_mte2', 'launch', 'compile')."},
                "before_us": {"type": "number", "description": "Baseline device latency in microseconds (same card)."},
                "after_us": {"type": "number", "description": "Optimized device latency in microseconds (same card)."},
                "metric_note": {"type": "string", "description": "Optional measurable proof if not simple before/after us (e.g. score or MFU/BW delta)."},
                "cold_l2": {"type": "boolean", "description": "Whether latency was measured with >=160 MiB L2 flush (COLD)."},
                "accuracy_pass": {"type": "boolean", "description": "Whether FP64/oracle accuracy and bitwise determinism passed (required true for type='win')."},
                "shape_regime": {"type": "string", "description": "Relevant shape regime (e.g. 'large', 'decode-tiny', 'all-20-public')."},
                "supersedes": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional old card ID(s) replaced by this better approach; old cards are auto-marked superseded and hidden from default search.",
                },
                "tags": {"type": "array", "items": {"type": "string"}, "description": "Searchable tags."},
                "summary": {"type": "string", "description": "1-2 sentence high-signal takeaway (>= 10 chars)."},
                "trigger_bounds": {
                    "type": "string",
                    "description": (
                        "REQUIRED for win/pattern/compiler_trick (>= 12 chars, non-placeholder): concrete physical thresholds, "
                        "shape/dtype/memory bounds where this optimization applies (e.g. 'working_set >= 160 MiB on 128 MiB L2, streaming reads')."
                    ),
                },
                "anti_conditions": {
                    "type": "string",
                    "description": (
                        "REQUIRED for win/pattern/compiler_trick (>= 12 chars, non-placeholder): known shapes/distributions/regimes "
                        "where this optimization regresses or does NOT apply (prevents teammates from blindly applying and regressing)."
                    ),
                },
                "general_principle": {
                    "type": "string",
                    "description": (
                        "REQUIRED for win/pattern/compiler_trick (>= 15 chars, non-placeholder, must NOT contain the operator name): "
                        "portable, operator-agnostic hardware/compiler law stripped of operator-specific function/macro names."
                    ),
                },
                "actionable_recipe": {
                    "type": "string",
                    "description": (
                        "REQUIRED for win/pattern/compiler_trick (>= 12 chars): concise 1-4 line reusable optimization recipe "
                        "(trigger condition + exact code/tiling/flag fix + expected effect), returned inline in kb_search and kb_playbook."
                    ),
                },
                "allow_duplicate": {
                    "type": "boolean",
                    "default": False,
                    "description": "Override near-duplicate active card block only if genuinely distinct from the flagged existing card.",
                },
                "body": {
                    "type": "string",
                    "description": (
                        "Detailed markdown evidence (>= 25 chars): root cause / PMU or IR evidence, "
                        "minimal code pattern or error message, caveats. Never include personal paths or secrets."
                    ),
                },
                "author": {"type": "string", "description": "Optional contributor handle override."},
            },
            "required": ["type", "title", "operator", "frontend", "soc", "cann", "bottleneck", "summary", "body"],
        },
    },
    {
        "name": "kb_verify",
        "description": (
            "Append a peer verification record to an existing card without modifying the original file. "
            "Use verdict='reproduced' (promotes candidate -> verified), 'disputed', or 'obsolete'."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "card_id": {"type": "string", "description": "Exact card ID to verify."},
                "verdict": {"type": "string", "enum": list(kb_sync.VALID_VERDICTS)},
                "note": {"type": "string", "description": "Observed result / hardware / shape details (>= 8 chars)."},
                "soc": {"type": "string", "description": "Hardware where verification was run."},
                "cann": {"type": "string", "description": "CANN / compiler version where verification was run."},
                "author": {"type": "string", "description": "Optional verifier handle override."},
            },
            "required": ["card_id", "verdict", "note"],
        },
    },
    {
        "name": "kb_board",
        "description": (
            "Read the merged team operator board (action='read') to see who is working on what and which dead ends "
            "are already ruled out, or update your own author shard (action='update') conflict-free."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["read", "update"], "default": "read"},
                "operator": {"type": "string", "description": "Operator name (optional for read, required for update)."},
                "stage": {"type": "string", "description": "Current stage for update (e.g. profiling, optimizing, porting-tilelang, blocked, done)."},
                "frontend": {"type": "string", "description": "Active frontend (tilelang, ascendc, triton-ascend, etc.)."},
                "best_metric": {"type": "string", "description": "Current best verified metric/score/latency."},
                "bottleneck": {"type": "string", "description": "Current #1 bottleneck."},
                "trying_now": {"type": "string", "description": "Current hypothesis being tested."},
                "dead_ends": {"type": "array", "items": {"type": "string"}, "description": "Short dead-end notes to append to your shard."},
                "next_step": {"type": "string", "description": "Planned next step."},
                "author": {"type": "string", "description": "Optional contributor handle override."},
                "force_pull": {"type": "boolean", "default": False},
            },
            "required": ["action"],
        },
    },
    {
        "name": "kb_sync_status",
        "description": (
            "Check live team KB repo configuration, git remote/branch status, index counts, and read-only freshness radar "
            "for optional companion repos (kernel source repo & public skill repo); optionally force an immediate git pull/fetch."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "force_pull": {"type": "boolean", "default": False},
            },
        },
    },
]


class MCPDispatcher:
    def __init__(
        self,
        *,
        kb_repo: Optional[Path] = None,
        kernel_repo: Optional[Path] = None,
        skill_repo: Optional[Path] = None,
        no_push: bool = False,
        no_pull: bool = False,
        allow_public_upstream: bool = False,
    ) -> None:
        self.kb_repo = kb_repo
        self.kernel_repo = kernel_repo
        self.skill_repo = skill_repo
        self.no_push = no_push
        self.no_pull = no_pull
        self.allow_public_upstream = allow_public_upstream

    def _call_tool(self, name: str, arguments: Dict[str, Any]) -> Tuple[Any, bool]:
        args = arguments or {}
        if name == "kb_playbook":
            res = kb_sync.kb_playbook(
                frontend=args.get("frontend"),
                bottleneck=args.get("bottleneck"),
                card_type=args.get("type"),
                operator=args.get("operator"),
                kernel_type=args.get("kernel_type"),
                include_dead_ends=bool(args.get("include_dead_ends", True)),
                only_verified=bool(args.get("only_verified", False)),
                max_per_group=int(args.get("max_per_group", 8)),
                kb_repo=self.kb_repo,
                kernel_repo=self.kernel_repo,
                skill_repo=self.skill_repo,
                force_pull=bool(args.get("force_pull", False)),
                no_pull=self.no_pull,
            )
            return res, False

        if name == "kb_search":
            res = kb_sync.kb_search(
                query=str(args.get("query") or ""),
                operator=args.get("operator"),
                frontend=args.get("frontend"),
                card_type=args.get("type"),
                bottleneck=args.get("bottleneck"),
                kernel_type=args.get("kernel_type"),
                status=args.get("status"),
                include_dead_ends=bool(args.get("include_dead_ends", True)),
                include_obsolete=bool(args.get("include_obsolete", False)),
                include_core=bool(args.get("include_core", True)),
                include_board=bool(args.get("include_board", True)),
                cross_operator_fallback=bool(args.get("cross_operator_fallback", True)),
                limit=int(args.get("limit", 8)),
                kb_repo=self.kb_repo,
                force_pull=bool(args.get("force_pull", False)),
                no_pull=self.no_pull,
            )
            return res, False

        if name == "kb_get":
            card_id = str(args.get("card_id") or "").strip()
            if not card_id:
                return {"found": False, "error": "Missing required argument 'card_id'."}, True
            res = kb_sync.kb_get(
                card_id,
                kb_repo=self.kb_repo,
                force_pull=bool(args.get("force_pull", False)),
                no_pull=self.no_pull,
            )
            return res, not bool(res.get("found"))

        if name == "kb_recent":
            res = kb_sync.kb_recent(
                hours=float(args.get("hours", 24.0)),
                operator=args.get("operator"),
                frontend=args.get("frontend"),
                card_type=args.get("type"),
                include_obsolete=bool(args.get("include_obsolete", False)),
                limit=int(args.get("limit", 15)),
                kb_repo=self.kb_repo,
                kernel_repo=self.kernel_repo,
                skill_repo=self.skill_repo,
                force_pull=bool(args.get("force_pull", False)),
                no_pull=self.no_pull,
            )
            return res, False

        if name == "kb_publish":
            res = kb_sync.kb_publish(
                args,
                kb_repo=self.kb_repo,
                push=not self.no_push,
                allow_public_upstream=self.allow_public_upstream,
            )
            return res, not bool(res.get("ok"))

        if name == "kb_verify":
            res = kb_sync.kb_verify(
                card_id=str(args.get("card_id") or ""),
                verdict=str(args.get("verdict") or ""),
                note=str(args.get("note") or ""),
                verifier=args.get("author"),
                soc=args.get("soc"),
                cann=args.get("cann"),
                kb_repo=self.kb_repo,
                push=not self.no_push,
                allow_public_upstream=self.allow_public_upstream,
            )
            return res, not bool(res.get("ok"))

        if name == "kb_board":
            action = str(args.get("action") or "read").strip().lower()
            if action == "read":
                res = kb_sync.kb_board_read(
                    operator=args.get("operator"),
                    kb_repo=self.kb_repo,
                    kernel_repo=self.kernel_repo,
                    skill_repo=self.skill_repo,
                    force_pull=bool(args.get("force_pull", False)),
                    no_pull=self.no_pull,
                )
                return res, False
            if action == "update":
                res = kb_sync.kb_board_update(
                    operator=str(args.get("operator") or ""),
                    stage=str(args.get("stage") or "active"),
                    frontend=args.get("frontend"),
                    best_metric=args.get("best_metric"),
                    bottleneck=args.get("bottleneck"),
                    trying_now=args.get("trying_now"),
                    dead_ends=args.get("dead_ends"),
                    next_step=args.get("next_step"),
                    author=args.get("author"),
                    kb_repo=self.kb_repo,
                    push=not self.no_push,
                    allow_public_upstream=self.allow_public_upstream,
                )
                return res, not bool(res.get("ok"))
            return {"ok": False, "error": f"Unknown kb_board action: {action!r}. Use 'read' or 'update'."}, True

        if name == "kb_sync_status":
            res = kb_sync.kb_sync_status(
                kb_repo=self.kb_repo,
                kernel_repo=self.kernel_repo,
                skill_repo=self.skill_repo,
                force_pull=bool(args.get("force_pull", False)),
                no_pull=self.no_pull,
            )
            return res, False

        raise KeyError(f"Unknown tool: {name}")

    def handle_message(self, msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Handle a single JSON-RPC 2.0 request/notification. Returns None for notifications."""
        method = msg.get("method")
        req_id = msg.get("id")
        is_notification = "id" not in msg

        if method == "notifications/initialized" or method == "notifications/cancelled":
            return None

        if method == "initialize":
            params = msg.get("params") or {}
            client_ver = str(params.get("protocolVersion") or "")
            proto_ver = client_ver if client_ver in SUPPORTED_PROTOCOL_VERSIONS else SUPPORTED_PROTOCOL_VERSIONS[0]
            result = {
                "protocolVersion": proto_ver,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                "instructions": SERVER_INSTRUCTIONS,
            }
            return None if is_notification else {"jsonrpc": "2.0", "id": req_id, "result": result}

        if method == "ping":
            return None if is_notification else {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return None if is_notification else {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}

        if method == "tools/call":
            params = msg.get("params") or {}
            tool_name = str(params.get("name") or "")
            tool_args = params.get("arguments") or {}
            try:
                payload, is_error = self._call_tool(tool_name, tool_args)
                result = {
                    "content": [{"type": "text", "text": json.dumps(payload, indent=2, ensure_ascii=False)}],
                    "isError": is_error,
                }
                return None if is_notification else {"jsonrpc": "2.0", "id": req_id, "result": result}
            except KeyError as exc:
                if is_notification:
                    return None
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": str(exc)},
                }
            except Exception as exc:
                err_payload = {"ok": False, "error": str(exc)}
                sys.stderr.write(f"[{SERVER_NAME}] tool '{tool_name}' error: {traceback.format_exc()}\n")
                sys.stderr.flush()
                result = {
                    "content": [{"type": "text", "text": json.dumps(err_payload, indent=2, ensure_ascii=False)}],
                    "isError": True,
                }
                return None if is_notification else {"jsonrpc": "2.0", "id": req_id, "result": result}

        if is_notification:
            return None
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }


# ---------------------------------------------------------------------------
# Stdio Transport (supports newline-delimited JSON-RPC AND Content-Length framing)
# ---------------------------------------------------------------------------

def _read_stdio_message(stream: Any) -> Optional[Tuple[Dict[str, Any], bool]]:
    """Return (parsed_message, used_content_length_framing) or None on EOF."""
    while True:
        line = stream.readline()
        if not line:
            return None
        stripped = line.strip()
        if not stripped:
            continue

        # LSP-style Content-Length framing compatibility
        if stripped.lower().startswith(b"content-length:"):
            length = int(stripped.split(b":", 1)[1].strip())
            while True:
                hdr = stream.readline()
                if not hdr or hdr in (b"\r\n", b"\n"):
                    break
            body = stream.read(length)
            if not body:
                return None
            return json.loads(body.decode("utf-8")), True

        # Standard MCP stdio newline-delimited JSON
        return json.loads(stripped.decode("utf-8")), False


def _write_stdio_message(stream: Any, payload: Dict[str, Any], use_content_length: bool) -> None:
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    if use_content_length:
        header = f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii")
        stream.write(header + raw)
    else:
        stream.write(raw + b"\n")
    stream.flush()


def run_stdio(dispatcher: MCPDispatcher) -> int:
    stdin_buf = sys.stdin.buffer
    stdout_buf = sys.stdout.buffer
    while True:
        try:
            item = _read_stdio_message(stdin_buf)
        except json.JSONDecodeError as exc:
            err = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {exc}"},
            }
            _write_stdio_message(stdout_buf, err, use_content_length=False)
            continue
        if item is None:
            return 0
        msg, use_cl = item
        resp = dispatcher.handle_message(msg)
        if resp is not None:
            _write_stdio_message(stdout_buf, resp, use_content_length=use_cl)


# ---------------------------------------------------------------------------
# Optional Streamable HTTP Transport (Zero External Dependencies)
# ---------------------------------------------------------------------------

def run_http(
    dispatcher: MCPDispatcher,
    *,
    host: str,
    port: int,
    auth_token: Optional[str] = None,
) -> int:
    class MCPHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write(f"[{SERVER_NAME}:http] {self.address_string()} - {fmt % args}\n")
            sys.stderr.flush()

        def _send_json(self, status: int, body: Any) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _check_auth(self) -> bool:
            if not auth_token:
                return True
            hdr = self.headers.get("Authorization") or ""
            parts = hdr.split(None, 1)
            if len(parts) != 2 or parts[0].lower() != "bearer":
                return False
            return hmac.compare_digest(parts[1].strip(), auth_token)

        def do_GET(self) -> None:  # noqa: N802
            if self.path.rstrip("/") == "/healthz":
                self._send_json(HTTPStatus.OK, {"ok": True, "server": SERVER_NAME, "version": SERVER_VERSION})
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Use POST /mcp for MCP JSON-RPC requests or GET /healthz."})

        def do_POST(self) -> None:  # noqa: N802
            if self.path.rstrip("/") not in ("", "/mcp"):
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown endpoint; use /mcp."})
                return
            if not self._check_auth():
                self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "Unauthorized"})
                return
            try:
                length = int(self.headers.get("Content-Length") or "0")
                raw = self.rfile.read(length)
                msg = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Invalid JSON: {exc}"}},
                )
                return

            if isinstance(msg, list):
                responses = [r for m in msg if (r := dispatcher.handle_message(m)) is not None]
                if not responses:
                    self.send_response(HTTPStatus.ACCEPTED)
                    self.end_headers()
                    return
                self._send_json(HTTPStatus.OK, responses)
                return

            resp = dispatcher.handle_message(msg)
            if resp is None:
                self.send_response(HTTPStatus.ACCEPTED)
                self.end_headers()
                return
            self._send_json(HTTPStatus.OK, resp)

    httpd = ThreadingHTTPServer((host, port), MCPHandler)
    sys.stderr.write(
        f"[{SERVER_NAME}] Listening on http://{host}:{port}/mcp "
        f"(auth={'enabled' if auth_token else 'disabled'}, kb_repo={dispatcher.kb_repo or kb_sync.resolve_kb_repo()})\n"
    )
    sys.stderr.flush()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Zero-dependency Dual-Mode MCP Server for ascend-kernel-opt live team KB"
    )
    ap.add_argument("--transport", choices=("stdio", "http"), default="stdio", help="MCP transport mode (default: stdio)")
    ap.add_argument("--host", default="127.0.0.1", help="HTTP bind host (only for --transport http)")
    ap.add_argument("--port", type=int, default=8765, help="HTTP bind port (only for --transport http)")
    ap.add_argument("--auth-token", help="Optional HTTP auth token (or set ASCEND_KB_HTTP_TOKEN)")
    ap.add_argument("--kb-repo", help="Path to private team KB git repo (overrides ASCEND_KB_REPO)")
    ap.add_argument("--kernel-repo", help="Optional path to team kernel source repo for read-only freshness radar (overrides ASCEND_KERNEL_REPO)")
    ap.add_argument("--skill-repo", help="Optional path to public skill repo for read-only freshness radar (overrides ASCEND_SKILL_REPO)")
    ap.add_argument("--no-push", action="store_true", help="Commit locally without git push (useful for offline tests)")
    ap.add_argument("--no-pull", action="store_true", help="Skip git pull on reads")
    ap.add_argument("--allow-public-upstream", action="store_true", help="Allow writes even if remote matches public upstream")
    args = ap.parse_args(argv)

    kb_repo = Path(os.path.expanduser(args.kb_repo)).resolve() if args.kb_repo else None
    kernel_repo = Path(os.path.expanduser(args.kernel_repo)).resolve() if args.kernel_repo else None
    skill_repo = Path(os.path.expanduser(args.skill_repo)).resolve() if args.skill_repo else None
    dispatcher = MCPDispatcher(
        kb_repo=kb_repo,
        kernel_repo=kernel_repo,
        skill_repo=skill_repo,
        no_push=args.no_push,
        no_pull=args.no_pull,
        allow_public_upstream=args.allow_public_upstream,
    )

    if args.transport == "http":
        token = args.auth_token or os.environ.get("ASCEND_KB_HTTP_TOKEN")
        return run_http(dispatcher, host=args.host, port=args.port, auth_token=token)
    return run_stdio(dispatcher)


if __name__ == "__main__":
    raise SystemExit(main())
