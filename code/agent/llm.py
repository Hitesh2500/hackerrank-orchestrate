"""Run one case through Claude (headless Claude Code CLI) with the case's MCP tools."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from .tools import plan_params_schema, tool_specs

CODE_DIR = Path(__file__).resolve().parents[1]
PROMPT_FILE = CODE_DIR / "agent" / "prompts" / "system.md"
SERVER = CODE_DIR / "agent" / "mcp_server.py"

ITEM_STR = {"type": "string"}
FINAL_SCHEMA = {
    "type": "object",
    "properties": {
        "plan_params": plan_params_schema(),
        "creative_recommendations": {"type": "array", "items": {"type": "object", "properties": {
            "ad_variant_id": {"type": ["string", "null"]}, "element": ITEM_STR, "proposed_change": ITEM_STR,
            "reference": {"type": ["string", "null"]}, "reason": ITEM_STR, "source_id": {"type": ["string", "null"]}},
            "required": ["ad_variant_id", "element", "proposed_change", "reference", "reason", "source_id"]}},
        "comparisons": {"type": "array", "items": {"type": "object", "properties": {
            "status": {"type": "string", "enum": ["analyzed", "proposed"]},
            "comparison_id": {"type": ["string", "null"]},
            "arms": {"type": "array", "items": ITEM_STR},
            "varied": {"type": "array", "items": ITEM_STR},
            "held_fixed": {"type": "array", "items": ITEM_STR},
            "finding": {"type": ["string", "null"]},
            "decision_rule": {"type": ["string", "null"]},
            "uses_test_pricing": {"type": "boolean"}},
            "required": ["status", "comparison_id", "arms", "varied", "held_fixed"]}},
        "evidence_refs": {"type": "array", "items": {"type": "object", "properties": {
            "source_id": ITEM_STR, "detail": ITEM_STR}, "required": ["source_id", "detail"]}},
        "rationale": ITEM_STR,
    },
    "required": ["plan_params", "creative_recommendations", "comparisons", "evidence_refs", "rationale"],
}

USER_PROMPT = ("Prepare the campaign plan for {case_id}. Start with get_case_evidence, use compute_plan for every "
               "number, inspect creatives or comparisons when the question needs them, then return the final JSON.")


def claude_bin() -> str:
    b = os.environ.get("CLAUDE_BIN") or shutil.which("claude")
    if not b:
        raise RuntimeError("Claude Code CLI not found. Install it and sign in (see code/README.md).")
    return b


def _strip_images(event: dict) -> dict:
    """Drop base64 image payloads from trace events (keeps the trace small)."""
    def walk(x):
        if isinstance(x, dict):
            if x.get("type") == "image" and isinstance(x.get("data"), str):
                return {**x, "data": f"<{len(x['data'])} base64 chars omitted>"}
            if isinstance(x.get("source"), dict) and isinstance(x["source"].get("data"), str):
                return {**x, "source": {**x["source"], "data": f"<{len(x['source']['data'])} base64 chars omitted>"}}
            return {k: walk(v) for k, v in x.items()}
        if isinstance(x, list):
            return [walk(v) for v in x]
        return x
    return walk(event)


def run_case(case_id: str, model: str, effort: str | None, trace_path: Path, timeout_s: int = 900) -> dict:
    """Returns {"final": dict|None, "result_event": dict|None, "error": str|None, "seconds": float}."""
    allowed = ",".join(f"mcp__campaign__{t['name']}" for t in tool_specs())
    with tempfile.TemporaryDirectory(prefix="campaign_") as tmp:
        cfg = Path(tmp) / "mcp.json"
        cfg.write_text(json.dumps({"mcpServers": {"campaign": {
            "type": "stdio", "command": sys.executable, "args": ["-I", str(SERVER), "--case", case_id]}}}))
        cmd = [claude_bin(), "-p", USER_PROMPT.format(case_id=case_id),
               "--output-format", "stream-json", "--verbose",
               "--model", model,
               "--mcp-config", str(cfg), "--strict-mcp-config",
               "--tools", "", "--allowedTools", allowed,
               "--json-schema", json.dumps(FINAL_SCHEMA),
               "--system-prompt-file", str(PROMPT_FILE),
               "--no-session-persistence"]
        if effort:
            cmd += ["--effort", effort]
        t0 = time.time()
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        result_event, err = None, None
        try:
            proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                                  timeout=timeout_s, cwd=tmp)
            lines = proc.stdout.splitlines()
            if proc.returncode != 0 and not lines:
                err = f"claude exited {proc.returncode}: {proc.stderr[-500:]}"
        except subprocess.TimeoutExpired as e:
            lines = (e.stdout or b"").decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
            lines = lines.splitlines()
            err = f"timeout after {timeout_s}s"
        with open(trace_path, "w", encoding="utf-8") as fh:
            for ln in lines:
                try:
                    ev = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                if ev.get("type") == "result":
                    result_event = ev
                if ev.get("type") == "stream_event":   # token deltas; full messages are kept
                    continue
                fh.write(json.dumps(_strip_images(ev), ensure_ascii=False) + "\n")
        seconds = round(time.time() - t0, 1)

    final = None
    if result_event is not None:
        so = result_event.get("structured_output")
        if isinstance(so, dict):
            final = so
        else:
            txt = result_event.get("result")
            if isinstance(txt, str):
                try:
                    final = json.loads(txt)
                except json.JSONDecodeError:
                    s, e = txt.find("{"), txt.rfind("}")
                    if s >= 0 and e > s:
                        try:
                            final = json.loads(txt[s:e + 1])
                        except json.JSONDecodeError:
                            final = None
        if result_event.get("is_error") and not err:
            err = f"result error: {result_event.get('subtype')} {str(result_event.get('result'))[:300]}"
    elif not err:
        err = "no result event"
    if final is None and not err:
        err = "final JSON missing or unparseable"
    return {"final": final, "result_event": result_event, "error": err, "seconds": seconds}
