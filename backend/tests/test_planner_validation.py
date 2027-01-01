from __future__ import annotations
import asyncio
import json
from unittest.mock import AsyncMock
import pytest
from app.action_registry import ActionRegistry
from app.agent import AgentCore, EmergencyStop
from app.controller import DesktopController
from app.database import Database
from app.providers import AIProviderManager, extract_json_object
from app.schemas import ActionType, AppSettings
from app.security import SafetyEngine
from app.vision import VisionEngine


def _make_agent(tmp_path):
    db = Database(tmp_path / "planner_val.db")
    settings = AppSettings()
    providers = AIProviderManager(settings)
    reg = ActionRegistry(DesktopController(), VisionEngine())
    agent = AgentCore(db, providers, reg, SafetyEngine(), EmergencyStop())
    return agent, providers


def test_valid_plan_parses_in_single_call(tmp_path):
    agent, providers = _make_agent(tmp_path)
    providers.chat = AsyncMock(
        return_value={
            "content": json.dumps(
                {
                    "goal": "Open Notepad",
                    "reasoning": "Launch Notepad",
                    "steps": [{"action_type": "open_app", "params": {"app": "notepad"}, "description": "Open Notepad"}],
                }
            ),
            "done_reason": "stop",
        }
    )
    plan = asyncio.run(agent.create_plan("Open Notepad"))
    assert len(plan.steps) == 1
    assert plan.steps[0].action_type == ActionType.OPEN_APP
    assert plan.steps[0].params["app"] == "notepad"
    assert providers.chat.await_count == 1


def test_explanatory_text_and_braces_around_json_extracted_cleanly(tmp_path):
    agent, providers = _make_agent(tmp_path)
    wrapped = (
        "Sure! Here is the plan you requested (note: {notepad} is allowlisted):\n"
        "```json\n"
        '{"goal": "Open Notepad", "reasoning": "Direct launch", "steps": [{"action_type": "open_app", "params": {"app": "notepad"}, "description": "Open Notepad"}]}\n'
        "```\n"
        "Hope this helps! {extra_note}"
    )
    assert "steps" in extract_json_object(wrapped)
    providers.chat = AsyncMock(return_value={"content": wrapped, "done_reason": "stop"})
    plan = asyncio.run(agent.create_plan("Open Notepad"))
    assert len(plan.steps) == 1
    assert plan.steps[0].params["app"] == "notepad"
    assert providers.chat.await_count == 1


def test_missing_steps_triggers_single_repair_then_succeeds(tmp_path):
    agent, providers = _make_agent(tmp_path)
    providers.chat = AsyncMock(
        side_effect=[
            {"content": json.dumps({"goal": "Open Notepad", "reasoning": "Oops forgot steps"}), "done_reason": "stop"},
            {
                "content": json.dumps(
                    {"goal": "Open Notepad", "steps": [{"action_type": "open_app", "params": {"app": "notepad"}, "description": "Open"}]}
                ),
                "done_reason": "stop",
            },
        ]
    )
    plan = asyncio.run(agent.create_plan("Open Notepad"))
    assert len(plan.steps) == 1
    assert providers.chat.await_count == 2


def test_empty_steps_fails_after_single_bounded_repair(tmp_path):
    agent, providers = _make_agent(tmp_path)
    providers.chat = AsyncMock(
        return_value={"content": json.dumps({"goal": "Open Notepad", "steps": []}), "done_reason": "stop"}
    )
    with pytest.raises(ValueError, match="non-empty 'steps' list"):
        asyncio.run(agent.create_plan("Open Notepad"))
    # Exactly 1 initial attempt + 1 bounded repair attempt (never infinite loop)
    assert providers.chat.await_count == 2


def test_malformed_and_truncated_json_rejected_after_single_repair(tmp_path):
    agent, providers = _make_agent(tmp_path)
    truncated = '{"goal": "Long task", "steps": [{"action_type": "open_app", "params": {"app": "chrome"}'
    providers.chat = AsyncMock(
        side_effect=[
            {"content": truncated, "done_reason": "length"},
            {"content": "not valid json at all", "done_reason": "stop"},
        ]
    )
    with pytest.raises(ValueError, match="valid JSON object"):
        asyncio.run(agent.create_plan("Long multi-step task"))
    assert providers.chat.await_count == 2
    # Confirm repair prompt explicitly flagged truncation
    second_call_msgs = providers.chat.call_args_list[1].args[0]
    assert "truncated" in second_call_msgs[-1]["content"].lower()


def test_partially_valid_plan_is_never_accepted_or_partially_executed(tmp_path):
    agent, providers = _make_agent(tmp_path)
    partial = {
        "goal": "Mixed valid and invalid",
        "steps": [
            {"action_type": "open_app", "params": {"app": "notepad"}, "description": "Valid step"},
            {"action_type": "open_app", "params": {"app": "powershell.exe"}, "description": "Blocked invalid step"},
        ],
    }
    providers.chat = AsyncMock(return_value={"content": json.dumps(partial), "done_reason": "stop"})
    with pytest.raises(ValueError, match="Plan validation failed"):
        asyncio.run(agent.create_plan("Open Notepad and PowerShell"))
    assert providers.chat.await_count == 2
