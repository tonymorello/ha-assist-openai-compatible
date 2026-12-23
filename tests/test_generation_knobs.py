"""Knobs adopted from skye-harris/hass_local_openai_llm.

History trimming (rounds stay whole), prior-thinking replay for the Chat
dialect, and the generation-complete event.
"""

from unittest.mock import AsyncMock

import pytest
from homeassistant.components import conversation
from homeassistant.core import Context, HomeAssistant
from homeassistant.data_entry_flow import FlowResultType

from custom_components.ha_assist_openai_compatible.const import (
    CONF_API_DIALECT,
    CONF_CHAT_MODEL,
    CONF_INCLUDE_PRIOR_THINKING,
    CONF_MAX_HISTORY_ROUNDS,
    CONF_REASONING_ONLY_FIRST,
    SECTION_PERSONA,
    CONF_TEMPERATURE,
    CONF_TOP_P,
    DIALECT_CHAT,
    EVENT_GENERATION_COMPLETE,
    UI_USE_SERVER_DEFAULTS,
)
from custom_components.ha_assist_openai_compatible.entity import (
    _chat_messages_from_input,
    _trim_history_rounds,
)
from pytest_homeassistant.common import MockConfigEntry

from . import create_message_item, field_marker

MODEL = "gyro-m"


# ---------------------------------------------------------------------------
# History trim (pure)
# ---------------------------------------------------------------------------


def _msg(role: str, text: str) -> dict:
    return {"type": "message", "role": role, "content": text}


def _call(call_id: str) -> dict:
    return {
        "type": "function_call",
        "call_id": call_id,
        "name": "GetTime",
        "arguments": "{}",
    }


def _output(call_id: str) -> dict:
    return {"type": "function_call_output", "call_id": call_id, "output": "noon"}


def test_trim_zero_keeps_only_current_round() -> None:
    messages = [
        _msg("system", "be nice"),
        _msg("user", "first"),
        _msg("assistant", "answer one"),
        _msg("user", "second"),
    ]
    assert _trim_history_rounds(messages, 0) == [
        _msg("system", "be nice"),
        _msg("user", "second"),
    ]


def test_trim_keeps_requested_previous_rounds() -> None:
    messages = [
        _msg("system", "be nice"),
        _msg("user", "one"),
        _msg("assistant", "a1"),
        _msg("user", "two"),
        _msg("assistant", "a2"),
        _msg("user", "three"),
    ]
    assert _trim_history_rounds(messages, 1) == [
        _msg("system", "be nice"),
        _msg("user", "two"),
        _msg("assistant", "a2"),
        _msg("user", "three"),
    ]
    assert _trim_history_rounds(messages, 2) == messages


def test_trim_tool_round_stays_whole() -> None:
    """A round includes the assistant's tool call and its result: dropping
    mid-round would hand the server an orphaned tool output."""
    messages = [
        _msg("developer", "persona"),
        _msg("system", "extra instructions"),
        _msg("user", "what time"),
        _call("c1"),
        _output("c1"),
        _msg("assistant", "it is noon"),
        _msg("user", "thanks"),
    ]
    assert _trim_history_rounds(messages, 0) == [
        _msg("developer", "persona"),
        _msg("system", "extra instructions"),
        _msg("user", "thanks"),
    ]
    kept = _trim_history_rounds(messages, 1)
    assert kept[2:] == messages[2:]
    assert all(item.get("type") != "function_call_output" for item in kept[:2])


def test_trim_no_user_message_is_noop() -> None:
    messages = [_msg("system", "be nice"), _msg("assistant", "hmm")]
    assert _trim_history_rounds(messages, 0) == messages


# ---------------------------------------------------------------------------
# Prior-thinking replay (Chat dialect)
# ---------------------------------------------------------------------------

_REASONING_ITEMS = [
    {
        "type": "reasoning",
        "id": "r1",
        "summary": [
            {"type": "reasoning_summary_text", "text": "think one"},
            {"type": "reasoning_summary_text", "text": "think two"},
        ],
    },
    {"type": "message", "role": "assistant", "content": "the answer"},
]


def test_prior_thinking_replayed_by_default() -> None:
    messages = _chat_messages_from_input(_REASONING_ITEMS)
    assert messages == [
        {"role": "assistant", "content": None, "reasoning_content": "think one\nthink two"},
        {"role": "assistant", "content": "the answer"},
    ]


def test_prior_thinking_off_stays_dropped() -> None:
    assert _chat_messages_from_input(
        _REASONING_ITEMS, include_reasoning=False
    ) == [{"role": "assistant", "content": "the answer"}]


def test_encrypted_only_reasoning_never_replayed() -> None:
    items = [
        {"type": "reasoning", "id": "r1", "summary": [], "encrypted_content": "zzz"},
        {"type": "message", "role": "assistant", "content": "answer"},
    ]
    assert _chat_messages_from_input(items) == [
        {"role": "assistant", "content": "answer"}
    ]


# ---------------------------------------------------------------------------
# End-to-end: slot pinning, trim on a live conversation, the event
# ---------------------------------------------------------------------------


def _conversation_subentry(entry: MockConfigEntry):
    return next(
        s for s in entry.subentries.values() if s.subentry_type == "conversation"
    )


async def _set_profile(hass: HomeAssistant, entry: MockConfigEntry, **extra) -> None:
    subentry = _conversation_subentry(entry)
    hass.config_entries.async_update_subentry(
        entry, subentry, data={**subentry.data, CONF_CHAT_MODEL: MODEL, **extra}
    )
    await hass.config_entries.async_reload(entry.entry_id)


async def _converse(hass: HomeAssistant, agent_id: str, text: str, conversation_id=None):
    return await conversation.async_converse(
        hass, text, conversation_id, Context(), agent_id=agent_id
    )


async def _queue(mock_create_stream: AsyncMock, text: str) -> None:
    mock_create_stream.return_value = [
        create_message_item(id="msg_A", text=text, output_index=0)
    ]


async def test_history_trim_applies_to_live_conversation(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component,
    mock_create_stream: AsyncMock,
) -> None:
    await _set_profile(hass, mock_config_entry, **{CONF_MAX_HISTORY_ROUNDS: 0})
    await _queue(mock_create_stream, "first answer")
    await _converse(hass, mock_config_entry.entry_id, "the long first question", "conv-1")
    await _queue(mock_create_stream, "second answer")
    await _converse(hass, mock_config_entry.entry_id, "second question", "conv-1")

    blob = " ".join(
        str(item) for item in mock_create_stream.call_args.kwargs["input"]
    )
    assert "second question" in blob
    assert "the long first question" not in blob
    assert "first answer" not in blob


async def test_generation_event_fired_per_request(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component,
    mock_create_stream: AsyncMock,
) -> None:
    fired: list = []
    hass.bus.async_listen(EVENT_GENERATION_COMPLETE, lambda event: fired.append(event))

    await _set_profile(hass, mock_config_entry)
    await _queue(mock_create_stream, "Hello!")
    await _converse(hass, mock_config_entry.entry_id, "hi")
    await hass.async_block_till_done()

    assert len(fired) == 1
    data = fired[0].data
    assert data["status"] == "completed"
    assert data["model"] == MODEL
    assert data["dialect"] == "responses"
    assert data["iteration"] == 1
    assert data["duration_seconds"] >= 0
    assert data["time_to_first_token_ms"] is not None


async def test_generation_event_reports_incomplete(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component,
    mock_create_stream: AsyncMock,
) -> None:
    from . import LITELLM_COMPLETED_INCOMPLETE

    fired: list = []
    hass.bus.async_listen(EVENT_GENERATION_COMPLETE, lambda event: fired.append(event))

    await _set_profile(hass, mock_config_entry)
    mock_create_stream.return_value = [
        [
            *create_message_item(id="msg_A", text="cut off", output_index=0),
            LITELLM_COMPLETED_INCOMPLETE,
        ]
    ]
    await _converse(hass, mock_config_entry.entry_id, "hi")
    await hass.async_block_till_done()

    assert len(fired) == 1
    assert fired[0].data["status"] == "incomplete"


async def test_knobs_round_trip_through_config_flow(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component,
) -> None:
    """Explicit knob values survive the flow; defaults and blanks do not.

    The history trim rides the first screen with the model settings; the
    reasoning toggles live on the reasoning step with the effort dropdown;
    the replay toggle is only rendered for the Chat dialect that consumes it.
    """
    subentry = _conversation_subentry(mock_config_entry)
    flow = await mock_config_entry.start_subentry_reconfigure_flow(
        hass, subentry.subentry_id
    )
    result = await hass.config_entries.subentries.async_configure(
        flow["flow_id"],
        {
            SECTION_PERSONA: {"prompt": "keep it short"},
            CONF_API_DIALECT: DIALECT_CHAT,
            CONF_MAX_HISTORY_ROUNDS: 0,
        },
    )
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "turn_settings"

    result = await hass.config_entries.subentries.async_configure(flow["flow_id"], {})
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "tools_settings"

    result = await hass.config_entries.subentries.async_configure(flow["flow_id"], {})
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "reasoning_settings"

    result = await hass.config_entries.subentries.async_configure(
        flow["flow_id"],
        {CONF_REASONING_ONLY_FIRST: True, CONF_INCLUDE_PRIOR_THINKING: False},
    )
    await hass.async_block_till_done()
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "reconfigure_successful"

    assert subentry.data[CONF_MAX_HISTORY_ROUNDS] == 0
    assert subentry.data[CONF_REASONING_ONLY_FIRST] is True
    assert subentry.data[CONF_INCLUDE_PRIOR_THINKING] is False

    # Second pass: HA fills unsubmitted fields from the schema default —
    # which is the stored value — so a checked toggle re-stays checked and a
    # stored deviation survives a form nobody touched. Toggling off removes.
    flow = await mock_config_entry.start_subentry_reconfigure_flow(
        hass, subentry.subentry_id
    )
    result = await hass.config_entries.subentries.async_configure(
        flow["flow_id"], {SECTION_PERSONA: {"prompt": "keep it short"}}
    )
    result = await hass.config_entries.subentries.async_configure(
        flow["flow_id"], {}
    )
    result = await hass.config_entries.subentries.async_configure(
        flow["flow_id"], {}
    )
    result = await hass.config_entries.subentries.async_configure(
        flow["flow_id"],
        # The chat dialect renders the replay toggle with its stored opt-out
        # as the shown default; a real form resubmits what it shows.
        {CONF_REASONING_ONLY_FIRST: False, CONF_INCLUDE_PRIOR_THINKING: False},
    )
    await hass.async_block_till_done()
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "reconfigure_successful"
    assert CONF_REASONING_ONLY_FIRST not in subentry.data
    # Fields re-submitted at their stored value stay as they were: the
    # opt-out of the replay and the trim.
    assert subentry.data[CONF_INCLUDE_PRIOR_THINKING] is False
    assert subentry.data[CONF_MAX_HISTORY_ROUNDS] == 0


async def _reach_turn_settings(hass: HomeAssistant, entry: MockConfigEntry) -> dict:
    """Drive a conversation reconfigure to the turn-settings screen."""
    subentry = _conversation_subentry(entry)
    flow = await entry.start_subentry_reconfigure_flow(hass, subentry.subentry_id)
    flow = await hass.config_entries.subentries.async_configure(flow["flow_id"], {})
    assert flow["type"] is FlowResultType.FORM
    assert flow["step_id"] == "turn_settings"
    return flow


@pytest.mark.parametrize(
    "payload",
    [{UI_USE_SERVER_DEFAULTS: True}, {}],
    ids=["checked", "absent"],
)
async def test_server_defaults_checkbox_drops_stored_sampling(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component,
    payload: dict,
) -> None:
    """Checked (or absent, which reads as checked) drops stored sampling.

    The checkbox itself is never stored; stored top_p/temperature leave
    options on save so the server's own defaults answer.
    """
    subentry = _conversation_subentry(mock_config_entry)
    hass.config_entries.async_update_subentry(
        mock_config_entry,
        subentry,
        data={CONF_CHAT_MODEL: MODEL, CONF_TOP_P: 0.9, CONF_TEMPERATURE: 0.4},
    )
    await hass.async_block_till_done()

    flow = await _reach_turn_settings(hass, mock_config_entry)
    # Stored sampling values make the checkbox read as unchecked.
    marker = field_marker(flow["data_schema"].schema, UI_USE_SERVER_DEFAULTS)
    assert marker is not None
    assert marker.default() is False

    result = await hass.config_entries.subentries.async_configure(
        flow["flow_id"], payload
    )
    assert result["step_id"] == "tools_settings"
    result = await hass.config_entries.subentries.async_configure(result["flow_id"], {})
    assert result["step_id"] == "reasoning_settings"
    result = await hass.config_entries.subentries.async_configure(result["flow_id"], {})
    await hass.async_block_till_done()
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "reconfigure_successful"

    assert CONF_TOP_P not in subentry.data
    assert CONF_TEMPERATURE not in subentry.data
    assert UI_USE_SERVER_DEFAULTS not in subentry.data


@pytest.mark.parametrize(
    ("top_p", "temperature"),
    [(1.0, 1.0), (0.9, 0.4)],
    ids=["api-default-values", "custom-values"],
)
async def test_unchecked_checkbox_stores_typed_values_verbatim(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component,
    top_p: float,
    temperature: float,
) -> None:
    """Unchecked stores exactly what was typed — even values equal to the
    API defaults: the explicit choice is the point."""
    subentry = _conversation_subentry(mock_config_entry)
    hass.config_entries.async_update_subentry(
        mock_config_entry, subentry, data={CONF_CHAT_MODEL: MODEL}
    )
    await hass.async_block_till_done()

    flow = await _reach_turn_settings(hass, mock_config_entry)
    # Nothing stored -> the checkbox reads as checked by default.
    marker = field_marker(flow["data_schema"].schema, UI_USE_SERVER_DEFAULTS)
    assert marker is not None
    assert marker.default() is True

    result = await hass.config_entries.subentries.async_configure(
        flow["flow_id"],
        {
            UI_USE_SERVER_DEFAULTS: False,
            CONF_TOP_P: top_p,
            CONF_TEMPERATURE: temperature,
        },
    )
    assert result["step_id"] == "tools_settings"
    result = await hass.config_entries.subentries.async_configure(result["flow_id"], {})
    assert result["step_id"] == "reasoning_settings"
    result = await hass.config_entries.subentries.async_configure(result["flow_id"], {})
    await hass.async_block_till_done()
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "reconfigure_successful"

    assert subentry.data[CONF_TOP_P] == top_p
    assert subentry.data[CONF_TEMPERATURE] == temperature
    assert UI_USE_SERVER_DEFAULTS not in subentry.data
