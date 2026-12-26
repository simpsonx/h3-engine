"""Minimalist FastMCP 3.0+ server for local MiniMax H3 engine (C6 contract).

Strictly exposes ONLY 4 tools with terse docstrings and zero-VRAM pre-flight validation:
1. list_presets
2. get_preset_detail
3. generate_video
4. get_job_status

Do NOT import ``torch`` at module import time.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
from typing import Any

from fastmcp import FastMCP

from src.validator import (
    ENGINE_ROOT,
    get_preset_detail_dict,
    list_presets_summary,
    validate_request,
)

logger = logging.getLogger("h3_engine.mcp_server")

JOBS_DIR = ENGINE_ROOT / "outputs"

mcp = FastMCP("minimax-h3-local")
_WORKER = None


def _get_worker():
    """Lazily import and start the serial background inference worker only when needed."""
    global _WORKER
    if _WORKER is None:
        from src.engine_worker import H3EngineWorker

        _WORKER = H3EngineWorker(outputs_dir=JOBS_DIR)
    return _WORKER


@mcp.tool()
def list_presets() -> dict[str, Any]:
    """List available MiniMax H3 generation presets."""
    return {"presets": list_presets_summary()}


@mcp.tool()
def get_preset_detail(preset: str) -> dict[str, Any]:
    """Get public capability details for a single preset name."""
    try:
        return {"ok": True, "preset": get_preset_detail_dict(preset)}
    except KeyError as exc:
        return {"ok": False, "error": str(exc)}


@mcp.tool()
def generate_video(
    prompt: str,
    preset: str = "prod_8step_v12_768p",
    width: int = 832,
    height: int = 480,
    num_frames: int = 124,
    seed: int = 42,
    first_frame: str | None = None,
    last_frame: str | None = None,
    ref_image: str | None = None,
    segments: int = 1,
    enable_dope_ref: bool | None = None,
) -> dict[str, Any]:
    """Validate and enqueue a local MiniMax H3 video+audio job."""
    request = {
        "prompt": prompt,
        "preset": preset,
        "width": width,
        "height": height,
        "num_frames": num_frames,
        "seed": seed,
        "first_frame": first_frame,
        "last_frame": last_frame,
        "ref_image": ref_image,
        "segments": segments,
        "enable_dope_ref": enable_dope_ref,
    }
    check = validate_request(request, allow_overrides=False)
    if not check["ok"]:
        return {
            "ok": False,
            "stage": "validation",
            "errors": check["errors"],
            "warnings": check["warnings"],
        }

    worker = _get_worker()
    job_id = worker.enqueue(check["normalized"])
    return {
        "ok": True,
        "job_id": job_id,
        "status": "queued",
        "warnings": check["warnings"],
    }


@mcp.tool()
def get_job_status(job_id: str) -> dict[str, Any]:
    """Poll status, progress, telemetry, and MP4 output path for a job."""
    status_path = JOBS_DIR / str(job_id).strip() / "status.json"
    if not status_path.is_file():
        return {"ok": False, "job_id": job_id, "error": "Job not found"}
    try:
        data = json.loads(status_path.read_text(encoding="utf-8"))
        return {"ok": True, **data}
    except Exception as exc:
        return {"ok": False, "job_id": job_id, "error": str(exc)}


def _rough_token_count(text: str) -> int:
    """Fast heuristic token estimate (~4 chars/token)."""
    return max(1, (len(text) + 3) // 4)


def estimate_tool_schema_tokens(server: FastMCP = mcp) -> dict[str, Any]:
    """Estimate cold-start token footprint of exported MCP tool schemas only."""
    raw = server.list_tools()
    if inspect.iscoroutine(raw):
        tools = asyncio.run(raw)
    else:
        tools = list(raw)

    schema_docs = []
    for t in tools:
        if hasattr(t, "to_mcp_tool"):
            mt = t.to_mcp_tool()
            d = (
                mt.model_dump()
                if hasattr(mt, "model_dump")
                else {"name": t.name, "description": t.description}
            )
            schema_docs.append(
                {
                    "name": d.get("name"),
                    "description": d.get("description"),
                    "input_schema": d.get("input_schema"),
                }
            )
        else:
            schema_docs.append(
                {
                    "name": getattr(t, "name", ""),
                    "description": getattr(t, "description", ""),
                    "parameters": getattr(t, "parameters", {}),
                }
            )

    schema_json = json.dumps(schema_docs, ensure_ascii=False)
    schema_tokens = _rough_token_count(schema_json)
    return {
        "tool_count": len(tools),
        "tool_names": [t.name for t in tools],
        "schema_chars": len(schema_json),
        "schema_tokens_est": schema_tokens,
        "total_tokens_est": schema_tokens,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    est = estimate_tool_schema_tokens(mcp)
    logger.info(
        "Starting FastMCP server 'minimax-h3-local' with %d tools (%s); schema~%d tok",
        est["tool_count"],
        est["tool_names"],
        est["schema_tokens_est"],
    )
    mcp.run()


if __name__ == "__main__":
    main()
