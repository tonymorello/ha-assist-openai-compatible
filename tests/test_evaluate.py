"""Decision-model evaluation: discovery, question shapes, answer validation."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from homeassistant import config_entries
from homeassistant.components import ai_task
from homeassistant.config_entries import ConfigSubentryData
from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import FlowResultType
from homeassistant.exceptions import HomeAssistantError

from custom_components.local_openai_compatible.ai_task import (
    _systemone_answer,
    _systemone_question,
    _systemone_url,
)
from custom_components.local_openai_compatible.const import (
    CONF_BASE_URL,
    CONF_CHAT_MODEL,
    CONF_CUSTOM_HEADERS,
    DOMAIN,
)
from custom_components.local_openai_compatible.model_list import (
    async_fetch_decision_model_ids,
)

from pytest_homeassistant_custom_component.common import MockConfigEntry

# The evaluation API (typed answers, the async_evaluate helper) landed in
# HA 2026.12; the published test harness still pins 2026.10.4, so tests that
# need it skip until the harness catches up. The subentry flow and discovery
# do not depend on the new API and run everywhere.
_HAS_EVALUATION = hasattr(ai_task, "async_evaluate")
requires_evaluation = pytest.mark.skipif(
    not _HAS_EVALUATION, reason="ai_task evaluation API requires Home Assistant 2026.12"
)


def _model(
    model_id: str,
    *,
    capabilities: dict | None = None,
    model_extra: dict | None = None,
) -> SimpleNamespace:
    """A registry entry as the SDK surfaces it: id plus loose fields.

    SimpleNamespace rather than MagicMock: capabilities must actually be absent
    (a MagicMock answers every attribute with a truthy object, which would
    make every model "advertise" something).
    """
    return SimpleNamespace(id=model_id, capabilities=capabilities, model_extra=model_extra)


def _client(models: list[SimpleNamespace]):
    client = MagicMock()
    client.with_options.return_value = client
    page = MagicMock()
    page.data = models
    client.models.list = AsyncMock(return_value=page)
    return client


async def test_decisions_found_via_llama_swap_capability() -> None:
    """llama-swap tags decision engines with capabilities.decisions."""
    client = _client(
        [
            _model("julia-1", capabilities={"decisions": True}),
            _model("gyro-m", capabilities={"completions": True}),
        ]
    )
    assert await async_fetch_decision_model_ids(client) == ["julia-1"]


async def test_decisions_found_via_litellm_mode() -> None:
    """LiteLLM describes decision models with a top-level mode instead."""
    client = _client(
        [
            _model("julia-1", model_extra={"mode": "decisions"}),
            _model("gyro-m", model_extra={"mode": "chat"}),
        ]
    )
    assert await async_fetch_decision_model_ids(client) == ["julia-1"]


async def test_describing_registry_filters_out_chat_models() -> None:
    """A registry that describes its models at all must not offer chat ones."""
    client = _client(
        [
            _model("julia-1", capabilities={"decisions": True}),
            _model("plain", capabilities={"completions": True}, model_extra={"mode": "chat"}),
            _model("whisper", model_extra={"mode": "audio_transcriptions"}),
        ]
    )
    assert await async_fetch_decision_model_ids(client) == ["julia-1"]


async def test_silent_registry_offers_everything() -> None:
    """api.openai.com describes nothing; a hand-typed model must stay valid."""
    client = _client([_model("gpt-4o"), _model("julia-alias")])
    assert await async_fetch_decision_model_ids(client) == ["gpt-4o", "julia-alias"]


def test_question_shapes_match_systemone() -> None:
    """HA question dicts pass through; only the name is attached."""
    assert _systemone_question(
        "urgent", {"type": "noul", "instructions": "Needs action now?"}
    ) == {"name": "urgent", "type": "noul", "instructions": "Needs action now?"}

    assert _systemone_question(
        "route",
        {
            "type": "choice",
            "instructions": "Which team?",
            "criteria": {"billing": "charges", "shipping": "delivery"},
        },
    ) == {
        "name": "route",
        "type": "choice",
        "instructions": "Which team?",
        "criteria": {"billing": "charges", "shipping": "delivery"},
    }

    assert _systemone_question(
        "severity",
        {
            "type": "score",
            "instructions": "How bad?",
            "criteria": ["fine", "concerning", "critical"],
        },
    ) == {
        "name": "severity",
        "type": "score",
        "instructions": "How bad?",
        "criteria": ["fine", "concerning", "critical"],
    }


def test_systemone_url_joins_under_v1() -> None:
    """The SDK normalizes base_url with a trailing slash; join appends."""
    client = MagicMock()
    client.base_url = httpx.URL("http://192.0.2.10:4000/v1/")
    assert _systemone_url(client) == "http://192.0.2.10:4000/v1/systemone"

    # The voice-list builder already defends against a slash-less base; keep
    # that behavior for a base handed in without one.
    client.base_url = httpx.URL("http://192.0.2.10:4000/v1")
    assert _systemone_url(client) == "http://192.0.2.10:4000/v1/systemone"


@requires_evaluation
def test_noul_answer_validates() -> None:
    answer = _systemone_answer(
        "urgent", {"type": "noul", "instructions": "x"}, {"type": "noul", "noul": 0.8383}
    )
    assert answer == ai_task.NoulAnswer(noul=0.8383)

    with pytest.raises(HomeAssistantError):
        _systemone_answer(
            "urgent",
            {"type": "noul", "instructions": "x"},
            {"type": "choice", "choice": "yes"},
        )
    with pytest.raises(HomeAssistantError):
        _systemone_answer("urgent", {"type": "noul", "instructions": "x"}, {"noul": "hot"})


@requires_evaluation
def test_choice_answer_validates() -> None:
    question = {
        "type": "choice",
        "instructions": "x",
        "criteria": {"billing": "b", "shipping": "s"},
    }
    answer = _systemone_answer(
        "route",
        question,
        {
            "type": "choice",
            "choice": "shipping",
            "probabilities": {"billing": 0.1, "shipping": 0.9},
        },
    )
    assert answer.choice == "shipping"
    assert answer.probabilities == {"billing": 0.1, "shipping": 0.9}

    # a choice outside the offered options
    with pytest.raises(HomeAssistantError):
        _systemone_answer(
            "route",
            question,
            {"type": "choice", "choice": "legal", "probabilities": {"billing": 1.0}},
        )
    # probabilities must cover exactly the criteria
    with pytest.raises(HomeAssistantError):
        _systemone_answer(
            "route",
            question,
            {"type": "choice", "choice": "billing", "probabilities": {"billing": 1.0}},
        )


@requires_evaluation
def test_score_answer_orders_probabilities_by_level() -> None:
    question = {"type": "score", "instructions": "x", "criteria": ["a", "b", "c"]}
    answer = _systemone_answer(
        "severity",
        question,
        {
            "type": "score",
            "score": 1.9,
            # endpoints key probabilities by level index as strings
            "probabilities": {"2": 0.05, "0": 0.1, "1": 0.85},
        },
    )
    assert answer == ai_task.ScoreAnswer(score=1.9, probabilities=[0.1, 0.85, 0.05])

    # a short probabilities dict cannot describe all levels
    with pytest.raises(HomeAssistantError):
        _systemone_answer(
            "severity",
            question,
            {"type": "score", "score": 1.0, "probabilities": {"0": 1.0}},
        )


def _evaluate_response(payload: dict) -> MagicMock:
    response = MagicMock()
    response.raise_for_status = MagicMock()
    response.json = MagicMock(return_value=payload)
    return response


async def _setup_evaluator(
    hass: HomeAssistant,
    post: AsyncMock,
    *,
    subentry_data: dict | None = None,
) -> MockConfigEntry:
    """Set up an entry with one ai_task_evaluate subentry on a stub client."""
    entry = MockConfigEntry(
        domain=DOMAIN,
        data={"api_key": "sk-test", CONF_BASE_URL: "http://192.0.2.10:4000/v1"},
        version=2,
        minor_version=7,
        subentries_data=[
            ConfigSubentryData(
                data=subentry_data or {CONF_CHAT_MODEL: "julia-1"},
                subentry_type="ai_task_evaluate",
                title="Evaluator",
                unique_id=None,
            ),
        ],
    )
    entry.add_to_hass(hass)

    with patch(
        "custom_components.local_openai_compatible.openai.AsyncOpenAI"
    ) as mock_client:
        client = mock_client.return_value
        client.platform_headers = lambda: {}
        client.models.list = AsyncMock()
        client.base_url = httpx.URL("http://192.0.2.10:4000/v1/")
        client.api_key = "sk-test"
        client._client.post = post
        await hass.config_entries.async_setup(entry.entry_id)
        await hass.async_block_till_done()
    assert entry.state.value == "loaded"
    return entry


@requires_evaluation
async def test_evaluate_end_to_end(hass: HomeAssistant) -> None:
    """The evaluate action reaches /v1/systemone and typed answers come back."""
    post = AsyncMock(
        return_value=_evaluate_response(
            {
                "model": "julia-1",
                "answers": {
                    "urgent": {"type": "noul", "noul": 0.91},
                    "route": {
                        "type": "choice",
                        "choice": "billing",
                        "probabilities": {"billing": 0.9, "shipping": 0.1},
                    },
                },
            }
        )
    )
    await _setup_evaluator(hass, post)

    result = await ai_task.async_evaluate(
        hass,
        task_name="triage",
        entity_id="ai_task.evaluator",
        state="Invoice arrived, tracking says delivered.",
        questions={
            "urgent": {"type": "noul", "instructions": "Needs action right now?"},
            "route": {
                "type": "choice",
                "instructions": "Which team?",
                "criteria": {"billing": "charges", "shipping": "delivery"},
            },
        },
    )

    assert result.answers["urgent"] == ai_task.NoulAnswer(noul=0.91)
    assert result.answers["route"].choice == "billing"

    url, kwargs = post.call_args[0][0], post.call_args[1]
    assert url == "http://192.0.2.10:4000/v1/systemone"
    assert kwargs["headers"]["Authorization"] == "Bearer sk-test"
    assert kwargs["json"]["model"] == "julia-1"
    assert kwargs["json"]["state"].startswith("Invoice arrived")
    names = {q["name"] for q in kwargs["json"]["questions"]}
    assert names == {"urgent", "route"}


@requires_evaluation
async def test_evaluate_custom_headers_ride_the_post(hass: HomeAssistant) -> None:
    """Profile headers reach the raw System One post; an explicit
    Authorization replaces the bearer the client built."""
    post = AsyncMock(
        return_value=_evaluate_response(
            {
                "model": "julia-1",
                "answers": {"urgent": {"type": "noul", "noul": 0.5}},
            }
        )
    )
    await _setup_evaluator(
        hass,
        post,
        subentry_data={
            CONF_CHAT_MODEL: "julia-1",
            CONF_CUSTOM_HEADERS: "Authorization: Token vault\nx-agent: judge",
        },
    )

    await ai_task.async_evaluate(
        hass,
        task_name="triage",
        entity_id="ai_task.evaluator",
        state="Anything",
        questions={
            "urgent": {"type": "noul", "instructions": "Needs action?"},
        },
    )

    headers = post.call_args[1]["headers"]
    assert headers["x-agent"] == "judge"
    assert headers["Authorization"] == "Token vault"


@requires_evaluation
async def test_evaluate_missing_answer_is_an_error(hass: HomeAssistant) -> None:
    """A proxy that drops a question must not silently return a partial result."""
    post = AsyncMock(
        return_value=_evaluate_response(
            {"answers": {"urgent": {"type": "noul", "noul": 0.4}}}
        )
    )
    await _setup_evaluator(hass, post)

    with pytest.raises(HomeAssistantError, match="no answer for route"):
        await ai_task.async_evaluate(
            hass,
            task_name="triage",
            entity_id="ai_task.evaluator",
            state="anything",
            questions={
                "urgent": {"type": "noul", "instructions": "x"},
                "route": {"type": "noul", "instructions": "y"},
            },
        )


@requires_evaluation
async def test_evaluate_connection_error_is_an_error(hass: HomeAssistant) -> None:
    post = AsyncMock(side_effect=httpx.ConnectError("down"))
    await _setup_evaluator(hass, post)

    with pytest.raises(HomeAssistantError, match="Error during evaluation"):
        await ai_task.async_evaluate(
            hass,
            task_name="triage",
            entity_id="ai_task.evaluator",
            state="anything",
            questions={"urgent": {"type": "noul", "instructions": "x"}},
        )


async def test_creating_evaluate_subentry(
    hass: HomeAssistant, mock_config_entry: MockConfigEntry, mock_init_component
) -> None:
    """The subentry flow offers a decision model and stores name + model."""
    result = await hass.config_entries.subentries.async_init(
        (mock_config_entry.entry_id, "ai_task_evaluate"),
        context={"source": config_entries.SOURCE_USER},
    )
    assert result.get("type") is not None
    assert result.get("type") == "form"
    assert result.get("step_id") == "init"

    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"],
        {"name": "Triage", CONF_CHAT_MODEL: "julia-1"},
    )
    assert result.get("type") == "create_entry"
    assert result.get("title") == "Triage"
    assert result.get("data") == {CONF_CHAT_MODEL: "julia-1"}

    new_subentry = next(
        s
        for s in mock_config_entry.subentries.values()
        if s.subentry_type == "ai_task_evaluate"
    )
    assert new_subentry.data[CONF_CHAT_MODEL] == "julia-1"


async def test_evaluate_subentry_not_loaded(
    hass: HomeAssistant, mock_config_entry: MockConfigEntry
) -> None:
    """Without a loaded entry the flow aborts rather than offering a form."""
    result = await hass.config_entries.subentries.async_init(
        (mock_config_entry.entry_id, "ai_task_evaluate"),
        context={"source": config_entries.SOURCE_USER},
    )
    assert result.get("type") == "abort"
    assert result.get("reason") == "entry_not_loaded"
