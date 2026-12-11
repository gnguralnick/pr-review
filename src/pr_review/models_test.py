from __future__ import annotations

import json
from pathlib import Path

from flask.testing import FlaskClient

from pr_review import models


def _option(option_id: str, label: str, reported: str | None, in_picker: bool = True) -> dict:
    # The shape the chat's GET /api/harnesses serves for each claude option.
    return {
        "id": option_id,
        "label": label,
        "efforts": [{"level": "low", "in_picker": True}],
        "supports_fast": False,
        "in_picker": in_picker,
        "harness_reported_model_id": reported,
    }


_CATALOG = {
    "claude": {
        "options": [
            _option("fable[1m]", "Fable 5.1", "claude-fable-5-1"),
            _option("opus[1m]", "Opus 5.5", "claude-opus-5-5"),
            _option("sonnet[1m]", "Sonnet 5", "claude-sonnet-5"),
            _option("haiku", "Haiku 4.5", "claude-haiku-4-5"),
            _option("claude-opus-4-8", "Opus 4.8", "claude-opus-4-8", in_picker=False),
        ],
    },
    "codex": {"options": [_option("gpt-5.6", "GPT 5.6", "gpt-5.6")]},
}


def test_the_list_is_the_chats_offered_claude_models_by_their_full_ids() -> None:
    offered = models.agent_models(fetch=lambda: _CATALOG)
    assert offered["source"] == "chat"
    assert offered["models"] == [
        {"id": "claude-fable-5-1", "label": "Fable 5.1"},
        {"id": "claude-opus-5-5", "label": "Opus 5.5"},
        {"id": "claude-sonnet-5", "label": "Sonnet 5"},
        {"id": "claude-haiku-4-5", "label": "Haiku 4.5"},
    ]
    assert offered["default"] == "claude-sonnet-5"


def test_a_model_the_chat_adds_is_offered_and_the_default_survives_its_removal() -> None:
    catalog = {"claude": {"options": [_option("opus[1m]", "Opus 6", "claude-opus-6"), _option("haiku", "Haiku 5", "claude-haiku-5")]}}
    offered = models.agent_models(fetch=lambda: catalog)
    assert [m["id"] for m in offered["models"]] == ["claude-opus-6", "claude-haiku-5"]
    # Sonnet 5 is gone, so the first offered model stands in as the default.
    assert offered["default"] == "claude-opus-6"


def test_the_built_in_list_stands_in_when_the_chat_does_not_answer() -> None:
    def down() -> dict:
        raise OSError("connection refused")

    offered = models.agent_models(fetch=down)
    assert offered["source"] == "built-in"
    assert [m["id"] for m in offered["models"]] == [model_id for model_id, _label in models.BUILT_IN_MODELS]


def test_the_list_is_reused_until_stale_and_a_fallback_retries_sooner() -> None:
    calls: list[int] = []
    clock = [1000.0]

    def fetch() -> dict:
        calls.append(1)
        return _CATALOG

    models.agent_models(fetch=fetch, now=lambda: clock[0])
    clock[0] += models._FRESH_S - 1
    models.agent_models(fetch=fetch, now=lambda: clock[0])
    assert len(calls) == 1
    clock[0] += 2
    models.agent_models(fetch=fetch, now=lambda: clock[0])
    assert len(calls) == 2

    models.reset_cache()

    def down() -> dict:
        calls.append(1)
        raise OSError("down")

    models.agent_models(fetch=down, now=lambda: clock[0])
    clock[0] += models._RETRY_S + 1
    assert models.agent_models(fetch=fetch, now=lambda: clock[0])["source"] == "chat"


def test_normalize_model_keeps_offered_ids_and_replaces_others_with_the_default() -> None:
    assert models.normalize_model("claude-opus-5-5", fetch=lambda: _CATALOG) == "claude-opus-5-5"
    # An older release's pick, a hidden option, and garbage all run on the default.
    for stale in ("claude-sonnet-4-6", "claude-opus-4-8", "gpt-4", None):
        assert models.normalize_model(stale, fetch=lambda: _CATALOG) == "claude-sonnet-5"


def test_the_endpoint_serves_the_list(client: FlaskClient) -> None:
    # The conftest keeps the real chat out of reach, so this is the built-in list.
    body = client.get("/api/agent-models").get_json()
    assert body["source"] == "built-in"
    assert body["default"] == "claude-sonnet-5"
    assert {"id": "claude-fable-5-1", "label": "Fable 5.1"} in body["models"]


def test_a_real_chat_catalog_parses_to_its_picker_and_matches_the_built_in_copy() -> None:
    # testdata/chat_harnesses.json is the chat's GET /api/harnesses answer as captured on
    # 2026-10-13 (its claude and codex catalogs), so a reshaped catalog fails here first.
    catalog = json.loads((Path(__file__).parent / "testdata" / "chat_harnesses.json").read_text())
    offered = models.agent_models(fetch=lambda: catalog)
    assert offered["source"] == "chat"
    assert tuple((m["id"], m["label"]) for m in offered["models"]) == models.BUILT_IN_MODELS
    assert offered["default"] == "claude-sonnet-5"
