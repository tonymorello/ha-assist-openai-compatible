"""Custom request arguments, headers, session metadata, reasoning-only-first, stop_talking.

Covers the per-profile request-argument passthrough (extra_body), entry-level HTTP
headers (extra_headers) with conversation_id rendering, session-id metadata with a
user-wins merge, disabling reasoning on follow-up tool-loop requests with a
fail-open retry, and the internal stop_talking tool that ends a turn silently.
"""

import httpx
from openai import BadRequestError
from unittest.mock import AsyncMock


from homeassistant.components import conversation
from homeassistant.core import Context, HomeAssistant
from homeassistant.data_entry_flow import FlowResultType
from homeassistant.setup import async_setup_component
from homeassistant.const import CONF_LLM_HASS_API, CONF_PROMPT
from homeassistant.helpers import intent, llm

from custom_components.ha_assist_openai_compatible.const import (
    CONF_CHAT_MODEL,
    CONF_CUSTOM_HEADERS,
    CONF_PASS_SESSION_ID,
    CONF_RECOMMENDED,
    CONF_REASONING_EFFORT,
    CONF_ALWAYS_FOLLOW_UP,
    CONF_ENABLE_FOLLOW_UP,
    CONF_ENABLE_SILENT_RESPONSES,
    CONF_REASONING_ONLY_FIRST,
    TOOL_NAME_STOP_TALKING,
    TOOL_NAME_FOLLOW_UP,
    CONF_REQUEST_PARAMETERS,
    DOMAIN,
)

from pytest_homeassistant.common import MockConfigEntry

from . import (
    create_function_tool_call_item,
    create_message_item,
    field_marker,
    field_selector,
)


async def _converse(
    hass: HomeAssistant, entry_id: str, text: str, conversation_id: str | None = None
):
    return await conversation.async_converse(
        hass, text, conversation_id, Context(), agent_id=entry_id
    )


def _conversation_subentry(entry: MockConfigEntry):
    return next(
        s for s in entry.subentries.values() if s.subentry_type == "conversation"
    )


async def _mock_response(mock_create_stream: AsyncMock, events) -> None:
    """Queue a list of Responses events for the next model request.

    The conftest `mock_create_stream` fixture auto-generates a real stream from
    whatever is popped off `return_value` per call, so replacing it with a one
    element list feeds the loop its next model reply. For multi-step loops a
    test sets `side_effect` instead.
    """
    mock_create_stream.return_value = [events]


# The layer assumes no vendor: it sends the model the profile explicitly names,
# so the conversation profile must carry one (there is no default model anymore).
MODEL = "gyro-m"


async def _set_chat_model(hass: HomeAssistant, entry: MockConfigEntry, *, extra=None):
    """Point the conversation profile at a chat model, optionally add profile
    keys, and reload so the entity picks up the subentry.

    The generalized layer sends no default model, so without this a profile
    with an empty chat_model raises "No chat model configured" and no model
    request is ever made.
    """
    subentry = _conversation_subentry(entry)
    data = {**subentry.data, CONF_CHAT_MODEL: MODEL}
    if extra:
        data.update(extra)
    hass.config_entries.async_update_subentry(entry, subentry, data=data)
    await hass.config_entries.async_reload(entry.entry_id)


# --- Feature 1: custom request parameters -> extra_body -----------------------


async def test_request_parameters_off_stores_nothing(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component,
    mock_create_stream: AsyncMock,
) -> None:
    """Unset feature sends no extra_body key at all."""
    await _set_chat_model(hass, mock_config_entry)
    await _mock_response(
        mock_create_stream,
        create_message_item(id="msg_A", text="Hello!", output_index=0),
    )
    await _converse(hass, mock_config_entry.entry_id, "hi")
    assert "extra_body" not in mock_create_stream.call_args.kwargs


async def test_request_parameters_rendered_into_extra_body(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component,
    mock_create_stream: AsyncMock,
) -> None:
    """Stored pair lists from older builds keep rendering (legacy path);
    typed literals (bool/int) survive."""
    await _set_chat_model(
        hass,
        mock_config_entry,
        extra={
            CONF_REQUEST_PARAMETERS: [
                "provider=litellm",
                "flag={{ true }}",
                "count={{ 7 }}",
            ]
        },
    )

    await _mock_response(
        mock_create_stream,
        create_message_item(id="msg_A", text="OK.", output_index=0),
    )
    await _converse(hass, mock_config_entry.entry_id, "hello")

    extra_body = mock_create_stream.call_args.kwargs["extra_body"]
    assert extra_body["provider"] == "litellm"
    assert extra_body["flag"] is True
    assert extra_body["count"] == 7


async def test_yaml_request_parameters_with_nesting(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component,
    mock_create_stream: AsyncMock,
) -> None:
    """YAML parameters: types come from YAML, nesting sends nested objects;
    template results keep their native type, as they always did."""
    await _set_chat_model(
        hass,
        mock_config_entry,
        extra={
            CONF_REQUEST_PARAMETERS: (
                "provider: litellm\n"
                "count: 7\n"
                "flag: true\n"
                "reasoning:\n"
                "  effort: low\n"
                'session: "{{ 1 + 1 }}"'
            )
        },
    )

    await _mock_response(
        mock_create_stream,
        create_message_item(id="msg_A", text="OK.", output_index=0),
    )
    await _converse(hass, mock_config_entry.entry_id, "hello")

    extra_body = mock_create_stream.call_args.kwargs["extra_body"]
    assert extra_body["provider"] == "litellm"
    assert extra_body["count"] == 7
    assert extra_body["flag"] is True
    assert extra_body["reasoning"] == {"effort": "low"}
    assert extra_body["session"] == 2


async def test_request_parameters_empty_keys_dropped(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component,
    mock_create_stream: AsyncMock,
) -> None:
    """Empty/blank keys are dropped; an item with no separator is ignored."""
    await _set_chat_model(
        hass,
        mock_config_entry,
        extra={CONF_REQUEST_PARAMETERS: ["=novalue", "keep=yes"]},
    )

    await _mock_response(
        mock_create_stream,
        create_message_item(id="msg_A", text="OK.", output_index=0),
    )
    await _converse(hass, mock_config_entry.entry_id, "hello")

    extra_body = mock_create_stream.call_args.kwargs["extra_body"]
    assert list(extra_body.keys()) == ["keep"]


# --- Feature 2: custom HTTP headers -> extra_headers --------------------------


async def test_custom_headers_sent_as_extra_headers(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component,
    mock_create_stream: AsyncMock,
) -> None:
    """Plain header values are sent verbatim."""
    hass.config_entries.async_update_entry(
        mock_config_entry,
        data={**mock_config_entry.data, CONF_CUSTOM_HEADERS: ["x-tenant=acme"]},
    )
    await hass.config_entries.async_reload(mock_config_entry.entry_id)
    await _set_chat_model(hass, mock_config_entry)

    await _mock_response(
        mock_create_stream,
        create_message_item(id="msg_A", text="Hello!", output_index=0),
    )
    result = await _converse(hass, mock_config_entry.entry_id, "hi")
    assert result.response.response_type is intent.IntentResponseType.ACTION_DONE
    headers = mock_create_stream.call_args.kwargs["extra_headers"]
    assert headers["x-tenant"] == "acme"


async def test_custom_header_renders_conversation_id(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component,
    mock_create_stream: AsyncMock,
) -> None:
    """A header template sees conversation_id in scope."""
    hass.config_entries.async_update_entry(
        mock_config_entry,
        data={
            **mock_config_entry.data,
            CONF_CUSTOM_HEADERS: ["x-conv={{ conversation_id }}"],
        },
    )
    await hass.config_entries.async_reload(mock_config_entry.entry_id)
    await _set_chat_model(hass, mock_config_entry)

    await _mock_response(
        mock_create_stream,
        create_message_item(id="msg_A", text="Hello!", output_index=0),
    )
    await _converse(hass, mock_config_entry.entry_id, "hi", conversation_id="sess-123")

    headers = mock_create_stream.call_args.kwargs["extra_headers"]
    assert headers["x-conv"] == "sess-123"


async def test_custom_header_template_error_sends_empty(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component,
    mock_create_stream: AsyncMock,
) -> None:
    """A broken header template logs a warning and sends an empty string."""
    hass.config_entries.async_update_entry(
        mock_config_entry,
        data={**mock_config_entry.data, CONF_CUSTOM_HEADERS: ["x-bad={{ 1 +"]},
    )
    await hass.config_entries.async_reload(mock_config_entry.entry_id)
    await _set_chat_model(hass, mock_config_entry)

    await _mock_response(
        mock_create_stream,
        create_message_item(id="msg_A", text="Hello!", output_index=0),
    )
    result = await _converse(hass, mock_config_entry.entry_id, "hi")
    assert result.response.response_type is intent.IntentResponseType.ACTION_DONE
    headers = mock_create_stream.call_args.kwargs["extra_headers"]
    assert headers["x-bad"] == ""


# --- Feature 2b: per-profile headers override the entry-level ones ------------


async def test_profile_header_overrides_entry_header(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component,
    mock_create_stream: AsyncMock,
) -> None:
    """Same name wins by the profile; the entry's spelling is kept."""
    hass.config_entries.async_update_entry(
        mock_config_entry,
        data={**mock_config_entry.data, CONF_CUSTOM_HEADERS: ["x-tenant=acme"]},
    )
    await hass.config_entries.async_reload(mock_config_entry.entry_id)
    await _set_chat_model(
        hass, mock_config_entry, extra={CONF_CUSTOM_HEADERS: "X-Tenant: nova"}
    )

    await _mock_response(
        mock_create_stream,
        create_message_item(id="msg_A", text="Hello!", output_index=0),
    )
    await _converse(hass, mock_config_entry.entry_id, "hi")

    headers = mock_create_stream.call_args.kwargs["extra_headers"]
    assert headers == {"x-tenant": "nova"}


async def test_profile_empty_value_drops_inherited_header(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component,
    mock_create_stream: AsyncMock,
) -> None:
    """An empty profile value removes the inherited header, not replaces it."""
    hass.config_entries.async_update_entry(
        mock_config_entry,
        data={
            **mock_config_entry.data,
            CONF_CUSTOM_HEADERS: ["x-tenant=acme", "x-keep=on"],
        },
    )
    await hass.config_entries.async_reload(mock_config_entry.entry_id)
    await _set_chat_model(
        hass, mock_config_entry, extra={CONF_CUSTOM_HEADERS: "x-tenant:"}
    )

    await _mock_response(
        mock_create_stream,
        create_message_item(id="msg_A", text="Hello!", output_index=0),
    )
    await _converse(hass, mock_config_entry.entry_id, "hi")

    headers = mock_create_stream.call_args.kwargs["extra_headers"]
    assert headers == {"x-keep": "on"}


async def test_profile_only_header_is_added(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component,
    mock_create_stream: AsyncMock,
) -> None:
    """With no entry-level headers, the profile's own are sent alone."""
    await hass.config_entries.async_reload(mock_config_entry.entry_id)
    await _set_chat_model(
        hass, mock_config_entry, extra={CONF_CUSTOM_HEADERS: "x-profile: solo"}
    )

    await _mock_response(
        mock_create_stream,
        create_message_item(id="msg_A", text="Hello!", output_index=0),
    )
    await _converse(hass, mock_config_entry.entry_id, "hi")

    headers = mock_create_stream.call_args.kwargs["extra_headers"]
    assert headers == {"x-profile": "solo"}


async def test_profile_header_renders_conversation_id(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component,
    mock_create_stream: AsyncMock,
) -> None:
    """Profile header templates share the entry-level rendering scope."""
    await hass.config_entries.async_reload(mock_config_entry.entry_id)
    await _set_chat_model(
        hass,
        mock_config_entry,
        extra={CONF_CUSTOM_HEADERS: 'x-conv: "{{ conversation_id }}"'},
    )

    await _mock_response(
        mock_create_stream,
        create_message_item(id="msg_A", text="Hello!", output_index=0),
    )
    await _converse(
        hass, mock_config_entry.entry_id, "hi", conversation_id="sess-777"
    )

    headers = mock_create_stream.call_args.kwargs["extra_headers"]
    assert headers["x-conv"] == "sess-777"


# --- Feature 3: pass session id -> metadata.session_id ------------------------


async def test_pass_session_id_sets_metadata(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component,
    mock_create_stream: AsyncMock,
) -> None:
    """Enabled + conversation_id present -> metadata.session_id."""
    subentry = _conversation_subentry(mock_config_entry)
    hass.config_entries.async_update_subentry(
        mock_config_entry,
        subentry,
        data={**subentry.data, CONF_PASS_SESSION_ID: True, CONF_CHAT_MODEL: MODEL},
    )
    await hass.config_entries.async_reload(mock_config_entry.entry_id)

    await _mock_response(
        mock_create_stream,
        create_message_item(id="msg_A", text="Hello!", output_index=0),
    )
    await _converse(hass, mock_config_entry.entry_id, "hi", conversation_id="conv-9")

    metadata = mock_create_stream.call_args.kwargs["metadata"]
    assert metadata["session_id"] == "conv-9"


async def test_pass_session_id_user_metadata_wins(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component,
    mock_create_stream: AsyncMock,
) -> None:
    """An explicit metadata request parameter wins over the session id."""
    subentry = _conversation_subentry(mock_config_entry)
    hass.config_entries.async_update_subentry(
        mock_config_entry,
        subentry,
        data={
            **subentry.data,
            CONF_PASS_SESSION_ID: True,
            CONF_CHAT_MODEL: MODEL,
            # metadata passed via extra_body is the user's explicit value.
            CONF_REQUEST_PARAMETERS: ['metadata={"session_id": "user-picked"}'],
        },
    )
    await hass.config_entries.async_reload(mock_config_entry.entry_id)

    await _mock_response(
        mock_create_stream,
        create_message_item(id="msg_A", text="Hello!", output_index=0),
    )
    await _converse(hass, mock_config_entry.entry_id, "hi", conversation_id="conv-9")

    kwargs = mock_create_stream.call_args.kwargs
    # setdefault never overwrites the user's own metadata key.
    assert kwargs["metadata"]["session_id"] == "user-picked"


# --- Feature 4: reasoning only first, fail-open -------------------------------


async def _enable_reasoning_profile(hass: HomeAssistant, entry: MockConfigEntry) -> None:
    subentry = _conversation_subentry(entry)
    hass.config_entries.async_update_subentry(
        entry,
        subentry,
        data={
            **subentry.data,
            CONF_LLM_HASS_API: [llm.LLM_API_ASSIST],
            CONF_CHAT_MODEL: "gpt-5",
            CONF_REASONING_EFFORT: "low",
            CONF_REASONING_ONLY_FIRST: True,
        },
    )
    await hass.config_entries.async_reload(entry.entry_id)


async def test_reasoning_disabled_on_followup_request(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component,
    mock_create_stream: AsyncMock,
) -> None:
    """First request keeps reasoning; the follow-up sends effort none."""
    await _enable_reasoning_profile(hass, mock_config_entry)
    await async_setup_component(hass, "light", {})
    hass.states.async_set("light.kitchen", "off")

    # First call: an assist tool call (loop continues). Second call: text.
    mock_create_stream.return_value = [
        create_function_tool_call_item(
            id="call_2",
            arguments='{"entity_id": "light.kitchen"}',
            call_id="call_2",
            name="HassTurnOn",
            output_index=0,
        ),
        create_message_item(id="msg_B", text="Done.", output_index=0),
    ]

    result = await conversation.async_converse(
        hass, "turn on the lights", None, Context(), agent_id=mock_config_entry.entry_id
    )

    assert result.response.response_type is intent.IntentResponseType.ACTION_DONE
    assert mock_create_stream.call_count == 2
    # First request keeps the configured reasoning effort (not disabled).
    assert mock_create_stream.call_args_list[0].kwargs["reasoning"]["effort"] != "none"
    # Follow-up request disables it.
    assert mock_create_stream.call_args_list[1].kwargs["reasoning"]["effort"] == "none"


async def test_reasoning_only_first_fail_open_on_bad_request(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component,
    mock_create_stream: AsyncMock,
) -> None:
    """A backend rejecting the follow-up disable retries once without it."""
    await _enable_reasoning_profile(hass, mock_config_entry)
    await async_setup_component(hass, "light", {})
    hass.states.async_set("light.kitchen", "off")

    bad_request = BadRequestError(
        response=httpx.Response(
            status_code=400, request=httpx.Request("POST", "https://x/v1/responses")
        ),
        body=None,
        message="reasoning.effort not supported",
    )

    # First: tool call. Second (follow-up, effort none): rejected. Third (retry,
    # reasoning restored): text ends the loop.
    mock_create_stream.return_value = [
        create_function_tool_call_item(
            id="c1",
            arguments='{"entity_id": "light.kitchen"}',
            call_id="c1",
            name="HassTurnOn",
            output_index=0,
        ),
        bad_request,
        create_message_item(id="msg_B", text="Done.", output_index=0),
    ]

    result = await conversation.async_converse(
        hass, "turn on the lights", None, Context(), agent_id=mock_config_entry.entry_id
    )

    assert result.response.response_type is intent.IntentResponseType.ACTION_DONE
    assert mock_create_stream.call_count == 3
    # Second request carries the follow-up override (effort none).
    assert mock_create_stream.call_args_list[1].kwargs["reasoning"]["effort"] == "none"
    # The retry restores the configured reasoning (not none).
    assert mock_create_stream.call_args_list[2].kwargs["reasoning"]["effort"] != "none"


# --- Feature 5: stop_talking --------------------------------------------------


async def test_stop_talking_exposed_in_tool_list(
    hass: HomeAssistant,
    mock_config_entry_with_assist: MockConfigEntry,
    mock_init_component,
    mock_create_stream: AsyncMock,
) -> None:
    """stop_talking joins the exposed tool list when tools are enabled."""
    await _set_chat_model(hass, mock_config_entry_with_assist)
    await _mock_response(
        mock_create_stream,
        create_message_item(id="msg_A", text="OK.", output_index=0),
    )
    await conversation.async_converse(
        hass, "hello", None, Context(), agent_id=mock_config_entry_with_assist.entry_id
    )
    tools = mock_create_stream.call_args.kwargs["tools"]
    names = [tool["name"] for tool in tools]
    assert TOOL_NAME_STOP_TALKING in names


async def test_stop_talking_ends_turn_with_empty_speech(
    hass: HomeAssistant,
    mock_config_entry_with_assist: MockConfigEntry,
    mock_init_component,
    mock_create_stream: AsyncMock,
) -> None:
    """A stop_talking call ends the turn silently with no follow-up request."""
    await _set_chat_model(hass, mock_config_entry_with_assist)
    await _mock_response(
        mock_create_stream,
        create_function_tool_call_item(
            id="call_1",
            arguments="{}",
            call_id="call_1",
            name=TOOL_NAME_STOP_TALKING,
            output_index=0,
        ),
    )
    result = await conversation.async_converse(
        hass, "be quiet", None, Context(), agent_id=mock_config_entry_with_assist.entry_id
    )

    assert result.response.response_type is intent.IntentResponseType.ACTION_DONE
    # Empty speech: nothing for TTS to speak.
    assert result.response.speech["plain"]["speech"] == ""
    # No follow-up model request after the halt.
    assert mock_create_stream.call_count == 1


async def test_stop_talking_recorded_without_error_result(
    hass: HomeAssistant,
    mock_config_entry_with_assist: MockConfigEntry,
    mock_init_component,
    mock_create_stream: AsyncMock,
) -> None:
    """The internal stop_talking call must not be executed through core's
    ChatLog llm_api lookup (the tool is never registered globally): that
    records 'Tool "stop_talking" not found' as an error on every call.

    The next turn on the same conversation replays the transcript, so the
    request history must carry exactly one successful function_call_output
    for the call — no error entry, no duplicate."""
    await _mock_response(
        mock_create_stream,
        create_function_tool_call_item(
            id="call_st",
            arguments="{}",
            call_id="call_st",
            name=TOOL_NAME_STOP_TALKING,
            output_index=0,
        ),
    )
    await _set_chat_model(hass, mock_config_entry_with_assist)
    result = await conversation.async_converse(
        hass, "be quiet", "conv_st", Context(), agent_id=mock_config_entry_with_assist.entry_id
    )
    assert result.response.response_type is intent.IntentResponseType.ACTION_DONE

    await _mock_response(
        mock_create_stream,
        create_message_item(id="msg_next", text="Back.", output_index=0),
    )
    await conversation.async_converse(
        hass, "hello again", "conv_st", Context(), agent_id=mock_config_entry_with_assist.entry_id
    )

    inputs = mock_create_stream.call_args_list[1].kwargs["input"]
    outputs = [
        m
        for m in inputs
        if m.get("type") == "function_call_output" and m.get("call_id") == "call_st"
    ]
    assert len(outputs) == 1, outputs
    assert outputs[0]["output"] == "{}"


async def test_reasoning_only_first_disables_without_configured_block(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component,
    mock_create_stream: AsyncMock,
) -> None:
    """Custom entry with effort left at the server default: the first request
    sends no reasoning block; the follow-up explicitly sends effort "none",
    like the effort dropdown's "off" option."""
    subentry = _conversation_subentry(mock_config_entry)
    hass.config_entries.async_update_subentry(
        mock_config_entry,
        subentry,
        data={
            **subentry.data,
            CONF_LLM_HASS_API: [llm.LLM_API_ASSIST],
            CONF_CHAT_MODEL: "gyro-m",
            CONF_REASONING_ONLY_FIRST: True,
        },
    )
    await hass.config_entries.async_reload(mock_config_entry.entry_id)
    await async_setup_component(hass, "light", {})
    hass.states.async_set("light.kitchen", "off")

    mock_create_stream.return_value = [
        create_function_tool_call_item(
            id="call_2",
            arguments='{"entity_id": "light.kitchen"}',
            call_id="call_2",
            name="HassTurnOn",
            output_index=0,
        ),
        create_message_item(id="msg_B", text="Done.", output_index=0),
    ]

    result = await conversation.async_converse(
        hass, "turn on the lights", None, Context(), agent_id=mock_config_entry.entry_id
    )

    assert result.response.response_type is intent.IntentResponseType.ACTION_DONE
    assert mock_create_stream.call_count == 2
    # First request: server default, nothing sent.
    assert "reasoning" not in mock_create_stream.call_args_list[0].kwargs
    # Follow-up: explicit disable.
    assert mock_create_stream.call_args_list[1].kwargs["reasoning"] == {"effort": "none"}


async def _enable_always_continue(hass: HomeAssistant, entry: MockConfigEntry) -> None:
    subentry = _conversation_subentry(entry)
    hass.config_entries.async_update_subentry(
        entry,
        subentry,
        data={
            **subentry.data,
            CONF_LLM_HASS_API: [llm.LLM_API_ASSIST],
            CONF_CHAT_MODEL: "gpt-5",
            CONF_ALWAYS_FOLLOW_UP: True,
        },
    )
    await hass.config_entries.async_reload(entry.entry_id)


async def test_follow_up_exposed_in_tool_list(
    hass: HomeAssistant,
    mock_config_entry_with_assist: MockConfigEntry,
    mock_init_component,
    mock_create_stream: AsyncMock,
) -> None:
    """follow_up joins the exposed tool list alongside stop_talking."""
    await _set_chat_model(hass, mock_config_entry_with_assist)
    await _mock_response(
        mock_create_stream,
        create_message_item(id="msg_A", text="OK.", output_index=0),
    )
    await conversation.async_converse(
        hass, "hello", None, Context(), agent_id=mock_config_entry_with_assist.entry_id
    )
    names = [tool["name"] for tool in mock_create_stream.call_args.kwargs["tools"]]
    assert TOOL_NAME_FOLLOW_UP in names
    assert TOOL_NAME_STOP_TALKING in names


async def test_follow_up_keeps_conversation_open_without_question(
    hass: HomeAssistant,
    mock_config_entry_with_assist: MockConfigEntry,
    mock_init_component,
    mock_create_stream: AsyncMock,
) -> None:
    """Text answer + follow_up call: speech is kept and continue_conversation
    is set without the answer ending in a question."""
    # The harness serves one item per model request: the response that
    # matters here is the follow_up tool call itself. (A real model emits
    # text and the tool call in one response; detection scans the full turn
    # either way.)
    await _set_chat_model(hass, mock_config_entry_with_assist)
    mock_create_stream.return_value = [
        create_function_tool_call_item(
            id="call_1",
            arguments="{}",
            call_id="call_1",
            name=TOOL_NAME_FOLLOW_UP,
            output_index=0,
        ),
    ]
    result = await conversation.async_converse(
        hass,
        "I am thinking of getting a corgi",
        None,
        Context(),
        agent_id=mock_config_entry_with_assist.entry_id,
    )

    assert result.continue_conversation is True
    # No extra model request after the follow-up signal.
    assert mock_create_stream.call_count == 1


async def test_follow_up_on_question_answer_is_nullified(
    hass: HomeAssistant,
    mock_config_entry_with_assist: MockConfigEntry,
    mock_init_component,
    mock_create_stream: AsyncMock,
) -> None:
    """Answer ending in '?' + a redundant follow_up call: the mic stays open
    from the question itself. Behavior must be identical to the non-question
    case — the call changes nothing, and no extra model request is made."""
    await _set_chat_model(hass, mock_config_entry_with_assist)
    mock_create_stream.return_value = [
        create_message_item(
            id="msg_A", text="The basement reads 21 degrees — is that right?", output_index=0
        ),
        create_function_tool_call_item(
            id="call_1",
            arguments="{}",
            call_id="call_1",
            name=TOOL_NAME_FOLLOW_UP,
            output_index=0,
        ),
    ]
    result = await conversation.async_converse(
        hass,
        "what's the basement temp?",
        None,
        Context(),
        agent_id=mock_config_entry_with_assist.entry_id,
    )

    assert result.continue_conversation is True
    assert mock_create_stream.call_count == 1


async def test_plain_answer_does_not_force_continue_without_toggle(
    hass: HomeAssistant,
    mock_config_entry_with_assist: MockConfigEntry,
    mock_init_component,
    mock_create_stream: AsyncMock,
) -> None:
    """Without the toggle and without the tool, the plugin does not force a
    follow-up (core's own heuristic is left untouched)."""
    await _set_chat_model(hass, mock_config_entry_with_assist)
    await _mock_response(
        mock_create_stream,
        create_message_item(id="msg_A", text="A corgi is a fine choice.", output_index=0),
    )
    result = await conversation.async_converse(
        hass, "hello", None, Context(), agent_id=mock_config_entry_with_assist.entry_id
    )
    assert result.continue_conversation is False


async def test_always_continue_toggle_forces_follow_up(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component,
    mock_create_stream: AsyncMock,
) -> None:
    """With the profile toggle on, any answer keeps the mic open."""
    await _enable_always_continue(hass, mock_config_entry)
    await _mock_response(
        mock_create_stream,
        create_message_item(id="msg_A", text="Done.", output_index=0),
    )
    result = await conversation.async_converse(
        hass, "hi", None, Context(), agent_id=mock_config_entry.entry_id
    )
    assert result.continue_conversation is True


async def test_stop_talking_overrides_always_continue(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component,
    mock_create_stream: AsyncMock,
) -> None:
    """stop_talking closes the follow-up even when always-continue is on."""
    await _enable_always_continue(hass, mock_config_entry)
    await _mock_response(
        mock_create_stream,
        create_function_tool_call_item(
            id="call_1",
            arguments="{}",
            call_id="call_1",
            name=TOOL_NAME_STOP_TALKING,
            output_index=0,
        ),
    )
    result = await conversation.async_converse(
        hass, "shut up", None, Context(), agent_id=mock_config_entry.entry_id
    )
    assert result.response.speech["plain"]["speech"] == ""
    assert result.continue_conversation is False


async def _set_voice_toggles(
    hass: HomeAssistant,
    entry: MockConfigEntry,
    *,
    silent: bool | None = None,
    follow: bool | None = None,
) -> None:
    subentry = _conversation_subentry(entry)
    data = {
        **subentry.data,
        CONF_LLM_HASS_API: [llm.LLM_API_ASSIST],
        CONF_CHAT_MODEL: "gpt-5",
    }
    if silent is not None:
        data[CONF_ENABLE_SILENT_RESPONSES] = silent
    if follow is not None:
        data[CONF_ENABLE_FOLLOW_UP] = follow
    hass.config_entries.async_update_subentry(entry, subentry, data=data)
    await hass.config_entries.async_reload(entry.entry_id)


async def test_tool_toggles_gate_exposure(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component,
    mock_create_stream: AsyncMock,
) -> None:
    """Turning a toggle off removes only its tool from the exposed list."""
    await _set_voice_toggles(hass, mock_config_entry, silent=False)
    await _mock_response(
        mock_create_stream,
        create_message_item(id="msg_A", text="OK.", output_index=0),
    )
    await conversation.async_converse(
        hass, "hello", None, Context(), agent_id=mock_config_entry.entry_id
    )
    names = [tool["name"] for tool in mock_create_stream.call_args.kwargs["tools"]]
    assert TOOL_NAME_STOP_TALKING not in names
    assert TOOL_NAME_FOLLOW_UP in names

    await _set_voice_toggles(hass, mock_config_entry, silent=True, follow=False)
    mock_create_stream.reset_mock()
    await _mock_response(
        mock_create_stream,
        create_message_item(id="msg_A", text="OK.", output_index=0),
    )
    await conversation.async_converse(
        hass, "hello", None, Context(), agent_id=mock_config_entry.entry_id
    )
    names = [tool["name"] for tool in mock_create_stream.call_args.kwargs["tools"]]
    assert TOOL_NAME_STOP_TALKING in names
    assert TOOL_NAME_FOLLOW_UP not in names


async def _reach_additional_step(
    hass: HomeAssistant, entry: MockConfigEntry
):
    """Drive a conversation subentry reconfigure to the additional step.

    HA's label widget became registry-backed in 2026.12, so these fields
    must no longer depend on it: the custom flow is what we assert here.
    """
    subentry = next(iter(entry.subentries.values()))
    flow = await entry.start_subentry_reconfigure_flow(hass, subentry.subentry_id)
    flow = await hass.config_entries.subentries.async_configure(
        flow["flow_id"],
        {
            CONF_RECOMMENDED: False,
            CONF_CHAT_MODEL: "gyro-m",
            CONF_PROMPT: "test prompt",
            CONF_LLM_HASS_API: ["assist"],
        },
    )
    assert flow["type"] is FlowResultType.FORM
    assert flow["step_id"] == "additional"
    return flow, subentry


async def test_request_parameters_field_is_local_editor(
    hass: HomeAssistant, mock_config_entry: MockConfigEntry, mock_init_component
) -> None:
    """The field is a local free-form editor — not a registry selector."""
    from homeassistant.helpers.selector import TemplateSelector

    flow, _ = await _reach_additional_step(hass, mock_config_entry)
    # The field rides in the context-injection section now — look through it.
    selector = field_selector(flow["data_schema"].schema, CONF_REQUEST_PARAMETERS)
    assert isinstance(selector, TemplateSelector)


async def test_request_parameters_multiline_persists_and_prefills(
    hass: HomeAssistant, mock_config_entry: MockConfigEntry, mock_init_component
) -> None:
    """Typed YAML is stored verbatim; reopening shows it back."""
    flow, subentry = await _reach_additional_step(hass, mock_config_entry)
    typed = 'x: 1\ny: "{{ 1 + 1 }}"\n\n  '
    flow = await hass.config_entries.subentries.async_configure(
        flow["flow_id"],
        {CONF_REQUEST_PARAMETERS: typed},
    )
    assert flow["type"] is FlowResultType.FORM
    assert flow["step_id"] == "tools"
    flow = await hass.config_entries.subentries.async_configure(flow["flow_id"], {})
    assert flow["type"] is FlowResultType.FORM
    assert flow["step_id"] == "model"
    flow = await hass.config_entries.subentries.async_configure(flow["flow_id"], {})
    assert flow["type"] is FlowResultType.ABORT

    stored = mock_config_entry.subentries[subentry.subentry_id]
    assert stored.data[CONF_REQUEST_PARAMETERS] == typed.strip()

    # The update schedules a reload; let it settle before reopening.
    await hass.async_block_till_done()

    # Reopening the same profile shows the YAML back.
    flow = await mock_config_entry.start_subentry_reconfigure_flow(
        hass, subentry.subentry_id
    )
    assert flow["type"] is FlowResultType.FORM, flow
    flow = await hass.config_entries.subentries.async_configure(
        flow["flow_id"],
        {
            CONF_RECOMMENDED: False,
            CONF_CHAT_MODEL: "gyro-m",
            CONF_PROMPT: "test prompt",
            CONF_LLM_HASS_API: ["assist"],
        },
    )
    # The field rides in the context-injection section now; its marker is
    # found through the grouping and still carries the stored YAML.
    marker = field_marker(flow["data_schema"].schema, CONF_REQUEST_PARAMETERS)
    assert marker is not None
    assert marker.description == {"suggested_value": 'x: 1\ny: "{{ 1 + 1 }}"'}
