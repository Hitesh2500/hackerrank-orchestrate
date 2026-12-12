"""Minimal MCP stdio server exposing CaseTools for one case.

    python3 code/agent/mcp_server.py --case case_43

Speaks newline-delimited JSON-RPC 2.0 (initialize, tools/list, tools/call, ping).
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.tools import CaseTools, tool_specs  # noqa: E402

SERVER_INFO = {"name": "campaign", "version": "1.0.0"}


def _text(obj) -> dict:
    return {"type": "text", "text": obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False, default=str)}


def call_tool(tools: CaseTools, name: str, args: dict) -> tuple[list[dict], bool]:
    if name == "get_case_evidence":
        return [_text(tools.get_case_evidence())], False
    if name == "get_ab_test":
        r = tools.get_ab_test(args["comparison_id"])
        return [_text(r)], "error" in r
    if name == "get_video_segments":
        r = tools.get_video_segments(args["delivery_id"])
        return [_text(r)], "error" in r
    if name == "get_record":
        r = tools.get_record(args["source_id"])
        return [_text(r)], "error" in r
    if name == "view_media":
        info, frames = tools.view_media(args["path"], args.get("times_ms"))
        content = [_text(info)]
        for label, b64 in frames:
            content.append(_text(label))
            content.append({"type": "image", "data": b64, "mimeType": "image/jpeg"})
        return content, False
    if name == "compute_plan":
        return [_text(tools.compute_plan(args.get("params") or {}))], False
    return [_text(f"unknown tool {name}")], True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    a = ap.parse_args()
    tools = CaseTools(a.case)
    specs = tool_specs()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        mid, method, params = msg.get("id"), msg.get("method"), msg.get("params") or {}
        if mid is None:           # notification
            continue
        try:
            if method == "initialize":
                result = {"protocolVersion": params.get("protocolVersion", "2025-06-18"),
                          "capabilities": {"tools": {"listChanged": False}}, "serverInfo": SERVER_INFO}
            elif method == "tools/list":
                result = {"tools": specs}
            elif method == "tools/call":
                try:
                    content, is_err = call_tool(tools, params["name"], params.get("arguments") or {})
                except Exception as e:  # tool errors go back to the model
                    content, is_err = [_text(f"{type(e).__name__}: {e}")], True
                result = {"content": content, "isError": is_err}
            elif method == "ping":
                result = {}
            else:
                resp = {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"unknown method {method}"}}
                print(json.dumps(resp), flush=True)
                continue
            print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": result}, default=str), flush=True)
        except Exception:
            err = {"code": -32603, "message": traceback.format_exc(limit=2)}
            print(json.dumps({"jsonrpc": "2.0", "id": mid, "error": err}), flush=True)


if __name__ == "__main__":
    main()
