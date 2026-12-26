"""Tests for src/mcp_server.py (C6 strictly 4-tool FastMCP contract)."""

from __future__ import annotations

import asyncio
import inspect
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.mcp_server as srv


def _get_tools():
    res = srv.mcp.list_tools()
    if inspect.iscoroutine(res):
        return asyncio.run(res)
    return list(res)


def test_strictly_four_tools_exported():
    tools = _get_tools()
    names = {t.name for t in tools}
    assert names == {
        "list_presets",
        "get_preset_detail",
        "generate_video",
        "get_job_status",
    }
    assert len(tools) == 4


def test_list_and_detail_presets():
    res = srv.list_presets()
    names = {p["name"] for p in res["presets"]}
    assert "prod_8step_v12_768p" in names
    assert "ref_dope_8step_v12_768p" in names
    assert "long_continue_8step_v12" in names

    detail = srv.get_preset_detail("prod_8step_v12_768p")
    assert detail["ok"] is True
    assert detail["preset"]["default_width"] == 832
    assert detail["preset"]["default_height"] == 480
    assert detail["preset"]["max_frames"] == 124
    assert detail["preset"]["max_segments"] == 1
    for forbidden in ("steps", "vram_limit_gb", "hardware_defaults", "dit", "vae", "turbo_lora", "offload_mode"):
        assert forbidden not in detail["preset"]

    missing = srv.get_preset_detail("nonexistent")
    assert missing["ok"] is False


def test_invalid_generate_video_rejected_zero_vram():
    res = srv.generate_video(prompt="", width=830, height=480, num_frames=100)
    assert res["ok"] is False
    assert res["stage"] == "validation"
    assert len(res["errors"]) >= 3


def test_get_job_status_missing():
    res = srv.get_job_status("h3_does_not_exist")
    assert res["ok"] is False


def test_token_budget_estimate():
    est = srv.estimate_tool_schema_tokens(srv.mcp)
    assert est["tool_count"] == 4
    print(f"\n[MCP Token Estimate] {est}")
    assert est["schema_tokens_est"] < 1500
    assert est["total_tokens_est"] < 4000
