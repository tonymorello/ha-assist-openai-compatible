"""Tests for local-first intent routing (built-in parser before the LLM)."""

from unittest.mock import AsyncMock

import pytest

from homeassistant.components import conversation
from homeassistant.components.homeassistant.exposed_entities import async_expose_entity
from homeassistant.components.intent import async_register_timer_handler
from homeassistant.core import Context, HomeAssistant
from homeassistant.helpers import intent
from homeassistant.setup import async_setup_component

from custom_components.ha_assist_openai_compatible.const import (
    CONF_CHAT_MODEL,
    CONF_LOCAL_INTENTS_FIRST,
)

from pytest_homeassistant.common import MockConfigEntry

from . import create_message_item

MODEL = "gyro-m"


async def _setup_local_engine(hass: HomeAssistant) -> None:
    """Set up core conversation machinery and expose a light."""
    await async_setup_component(hass, "homeassistant", {})
    await async_setup_component(hass, "conversation", {})
    await async_setup_component(hass, "intent", {})
    await async_setup_component(hass, "light", {})
    async_register_timer_handler(hass, "conversation.local_conversation", lambda: None)
    async_expose_entity(
        hass, "homeassistant_conversation_agent", "light.kitchen_light", True
    )
    hass.states.async_set(
        "light.kitchen_light", "off", {"friendly_name": "Kitchen Light"}
    )


async def _use_model(hass: HomeAssistant, entry: MockConfigEntry, *, extra=None):
    """Give the conversation profile a chat model (the layer sends no default),
    optionally with extra keys, and reload so the entity picks it up."""
    subentry = next(
        s for s in entry.subentries.values() if s.subentry_type == "conversation"
    )
    data = {**subentry.data, CONF_CHAT_MODEL: MODEL}
    if extra:
        data.update(extra)
    hass.config_entries.async_update_subentry(entry, subentry, data=data)
    await hass.config_entries.async_reload(entry.entry_id)


async def test_local_intent_answered_without_llm(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component,
    mock_create_stream: AsyncMock,
) -> None:
    """ "turn on kitchen light" is answered by core's engine; no model call."""
    await _setup_local_engine(hass)
    await _use_model(hass, mock_config_entry)

    result = await conversation.async_converse(
        hass,
        "turn on kitchen light",
        None,
        Context(),
        language="en",
        agent_id=mock_config_entry.entry_id,
    )

    assert mock_create_stream.call_count == 0, mock_create_stream.mock_calls
    assert result.response.response_type is intent.IntentResponseType.ACTION_DONE
    assert "Turned on" in result.response.speech["plain"]["speech"]


async def test_unmatched_text_escalates_to_llm(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component,
    mock_create_stream: AsyncMock,
) -> None:
    """Text the built-in parser cannot match reaches the model."""
    await _setup_local_engine(hass)
    await _use_model(hass, mock_config_entry)

    mock_create_stream.return_value = [
        create_message_item(id="msg_A", text="Hello!", output_index=0)
    ]

    result = await conversation.async_converse(
        hass,
        "tell me a joke about the weather",
        None,
        Context(),
        language="en",
        agent_id=mock_config_entry.entry_id,
    )

    assert mock_create_stream.call_count == 1
    assert result.response.speech["plain"]["speech"] == "Hello!"


async def test_local_answer_is_bridged_into_chat_log(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component,
    mock_create_stream: AsyncMock,
) -> None:
    """After a local answer, the next LLM turn sees the exchange in history."""
    await _setup_local_engine(hass)
    await _use_model(hass, mock_config_entry)

    first = await conversation.async_converse(
        hass,
        "turn on kitchen light",
        None,
        Context(),
        language="en",
        agent_id=mock_config_entry.entry_id,
    )
    conversation_id = first.conversation_id
    assert first.response.response_type is intent.IntentResponseType.ACTION_DONE
    assert mock_create_stream.call_count == 0

    mock_create_stream.return_value = [
        create_message_item(id="msg_A", text="Sure!", output_index=0)
    ]

    await conversation.async_converse(
        hass,
        "what did you just do?",
        conversation_id,
        Context(),
        language="en",
        agent_id=mock_config_entry.entry_id,
    )

    assert mock_create_stream.call_count == 1
    sent = str(mock_create_stream.call_args.kwargs["input"])
    assert "Turned on" in sent or "Kitchen Light" in sent, sent


@pytest.mark.parametrize(
    "mock_conversation_subentry_data", [{CONF_LOCAL_INTENTS_FIRST: False}]
)
async def test_opt_out_sends_everything_to_llm(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component,
    mock_create_stream: AsyncMock,
) -> None:
    """With the toggle off, even a matchable command goes to the model."""
    await _setup_local_engine(hass)
    await _use_model(hass, mock_config_entry)

    mock_create_stream.return_value = [
        create_message_item(id="msg_A", text="On it!", output_index=0)
    ]

    result = await conversation.async_converse(
        hass,
        "turn on kitchen light",
        None,
        Context(),
        language="en",
        agent_id=mock_config_entry.entry_id,
    )

    assert mock_create_stream.call_count == 1
    assert result.response.speech["plain"]["speech"] == "On it!"


async def test_greeting_goes_to_the_persona_agent(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component,
    mock_create_stream: AsyncMock,
) -> None:
    """HassRespond ("hello") is conversational: the LLM answers, not core."""
    await _setup_local_engine(hass)
    await _use_model(hass, mock_config_entry)

    mock_create_stream.return_value = [
        create_message_item(id="msg_A", text="Hey Tony.", output_index=0)
    ]

    result = await conversation.async_converse(
        hass,
        "hello",
        None,
        Context(),
        language="en",
        agent_id=mock_config_entry.entry_id,
    )

    assert mock_create_stream.call_count == 1
    assert result.response.speech["plain"]["speech"] == "Hey Tony."


async def test_tagged_transcript_answers_locally(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component,
    mock_create_stream: AsyncMock,
) -> None:
    """A diarized voice transcript ("[Tony] …") must still reach the
    local engine untagged — tagged text can never match a sentence
    trigger or hassil template, which pushed every voice utterance to
    the LLM (regression: live 2026-12-22)."""
    await _setup_local_engine(hass)
    await _use_model(hass, mock_config_entry)

    result = await conversation.async_converse(
        hass,
        "[Tony] turn on kitchen light",
        None,
        Context(),
        language="en",
        agent_id=mock_config_entry.entry_id,
    )

    assert mock_create_stream.call_count == 0, mock_create_stream.mock_calls
    assert result.response.response_type is intent.IntentResponseType.ACTION_DONE
    assert "Turned on" in result.response.speech["plain"]["speech"]


async def test_multi_segment_transcript_answers_from_final_segment(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component,
    mock_create_stream: AsyncMock,
) -> None:
    """The final tagged segment is the utterance directed at the
    assistant; ambient speech caught in the window must not swallow it."""
    await _setup_local_engine(hass)
    await _use_model(hass, mock_config_entry)

    result = await conversation.async_converse(
        hass,
        "[Unknown] Oh.\n[Tony] turn on kitchen light",
        None,
        Context(),
        language="en",
        agent_id=mock_config_entry.entry_id,
    )

    assert mock_create_stream.call_count == 0, mock_create_stream.mock_calls
    assert result.response.response_type is intent.IntentResponseType.ACTION_DONE


def test_local_intent_text_strip_and_passthrough() -> None:
    """_local_intent_text: untagged text passes through untouched;
    tags are stripped from the final segment; degenerate cases never
    feed the engine empty text or eat mid-sentence brackets."""
    from custom_components.ha_assist_openai_compatible.conversation import (
        _local_intent_text,
    )

    assert _local_intent_text("turn on kitchen light") == "turn on kitchen light"
    assert (
        _local_intent_text("[Tony] turn on kitchen light") == "turn on kitchen light"
    )
    assert (
        _local_intent_text("[Unknown] Oh.\n[Tony] turn on kitchen light")
        == "turn on kitchen light"
    )
    # Empty final segment: the request lives in the last non-empty one.
    assert (
        _local_intent_text("[Tony] dim the lights\n[Unknown] ") == "dim the lights"
    )
    # All segments empty: hand over the original, never an empty string.
    assert _local_intent_text("[Unknown] \n[Tony]") == "[Unknown] \n[Tony]"
    # Only line-initial tags are tags.
    assert _local_intent_text("the [brackets] stay") == "the [brackets] stay"
