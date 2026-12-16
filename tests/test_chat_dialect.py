"""The Chat Completions wire dialect.

Two layers are tested: the translation helpers (pure), and one end-to-end
turn per flow shape (plain text, tool round trip) proving the synthesized
events actually drive Home Assistant's chat log.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest  # noqa: F401  (pytest-asyncio auto mode is configured via pyproject)

from homeassistant.components import conversation
from homeassistant.core import Context, HomeAssistant
from homeassistant.helpers import intent
from openai.types.responses import (
    ResponseCompletedEvent,
    ResponseFunctionCallArgumentsDeltaEvent,
    ResponseFunctionCallArgumentsDoneEvent,
    ResponseIncompleteEvent,
    ResponseOutputItemAddedEvent,
    ResponseReasoningSummaryTextDeltaEvent,
    ResponseTextDeltaEvent,
)
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.local_openai_compatible.const import (
    CONF_API_DIALECT,
    CONF_CHAT_MODEL,
    CONF_LOCAL_INTENTS_FIRST,
    DIALECT_CHAT,
)
from custom_components.local_openai_compatible.entity import (
    _chat_kwargs_from_model_args,
    _chat_messages_from_input,
    _chat_stream_as_events,
)

MODEL = "some-local-model"


# ---------------------------------------------------------------------------
# Chunk-shaped fakes. The shim only reads attributes, so SimpleNamespace
# stands in for ChatCompletionChunk without fighting SDK constructor schemas.
# ---------------------------------------------------------------------------


def _chunk(
    content: str | None = None,
    reasoning: str | None = None,
    tool_calls: list[object] | None = None,
    finish_reason: str | None = None,
    usage: dict | None = None,
) -> SimpleNamespace:
    delta = SimpleNamespace(
        content=content, tool_calls=tool_calls, reasoning_content=reasoning
    )
    choice = SimpleNamespace(index=0, delta=delta, finish_reason=finish_reason)
    return SimpleNamespace(
        model=MODEL,
        choices=[choice],
        usage=(
            SimpleNamespace(
                prompt_tokens=usage.get("prompt_tokens", 0),
                completion_tokens=usage.get("completion_tokens", 0),
                total_tokens=usage.get("total_tokens", 0),
                prompt_tokens_details=None,
                completion_tokens_details=None,
            )
            if usage
            else None
        ),
    )


def _usage_chunk(prompt: int, completion: int) -> SimpleNamespace:
    """Servers with stream_options.include_usage send usage on an empty chunk."""
    return SimpleNamespace(
        model=MODEL,
        choices=[],
        usage=SimpleNamespace(
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=prompt + completion,
            prompt_tokens_details=SimpleNamespace(cached_tokens=0),
            completion_tokens_details=SimpleNamespace(reasoning_tokens=0),
        ),
    )


async def _collect(chunks: list[SimpleNamespace]):
    async def stream():
        for chunk in chunks:
            yield chunk

    return [event async for event in _chat_stream_as_events(stream())]


# ---------------------------------------------------------------------------
# Request translation
# ---------------------------------------------------------------------------


def test_messages_from_input_basic_and_roles() -> None:
    items = [
        {"type": "message", "role": "developer", "content": "You are terse."},
        {"type": "message", "role": "user", "content": "hi"},
    ]
    assert _chat_messages_from_input(items) == [
        {"role": "system", "content": "You are terse."},
        {"role": "user", "content": "hi"},
    ]


def test_messages_from_input_str_fallback() -> None:
    assert _chat_messages_from_input("hi") == [{"role": "user", "content": "hi"}]


def test_messages_from_input_parts_and_attachments() -> None:
    items = [
        {
            "type": "message",
            "role": "user",
            "content": [
                {"type": "input_text", "text": "look"},
                {"type": "input_image", "image_url": "data:image/png;base64,x"},
                {
                    "type": "input_file",
                    "filename": "a.pdf",
                    "file_data": "data:application/pdf;base64,y",
                },
            ],
        }
    ]
    (message,) = _chat_messages_from_input(items)
    assert message == {
        "role": "user",
        "content": [
            {"type": "text", "text": "look"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,x"}},
            {
                "type": "file",
                "file": {"filename": "a.pdf", "file_data": "data:application/pdf;base64,y"},
            },
        ],
    }


def test_messages_from_input_tool_round_trip() -> None:
    """Two function_call items merge into one assistant message; outputs
    follow as tool messages — the shape chat servers require."""
    items = [
        {"type": "message", "role": "user", "content": "what time is it"},
        {
            "type": "function_call",
            "call_id": "call_1",
            "name": "GetTime",
            "arguments": "{}",
            "status": "completed",
        },
        {
            "type": "function_call",
            "call_id": "call_2",
            "name": "GetLocation",
            "arguments": "{}",
            "status": "completed",
        },
        {"type": "function_call_output", "call_id": "call_1", "output": '"12:00"'},
        {"type": "function_call_output", "call_id": "call_2", "output": '"home"'},
        # Reasoning items are dropped: chat has no continuation for them.
        {
            "type": "reasoning",
            "id": "r1",
            "summary": [],
            "encrypted_content": "zzz",
        },
    ]
    messages = _chat_messages_from_input(items)
    assert messages == [
        {"role": "user", "content": "what time is it"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "GetTime", "arguments": "{}"},
                },
                {
                    "id": "call_2",
                    "type": "function",
                    "function": {"name": "GetLocation", "arguments": "{}"},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": '"12:00"'},
        {"role": "tool", "tool_call_id": "call_2", "content": '"home"'},
    ]


def test_kwargs_conversion() -> None:
    model_args = {
        "model": MODEL,
        "input": [{"type": "message", "role": "user", "content": "hi"}],
        "max_output_tokens": 500,
        "user": "conv-1",
        "store": False,
        "stream": True,
        "reasoning": {"effort": "low"},
        "temperature": 0.5,
        "text": {
            "format": {
                "type": "json_schema",
                "name": "answer",
                "schema": {"type": "object"},
                "strict": True,
            }
        },
        "tools": [
            {
                "type": "function",
                "name": "GetTime",
                "description": "Get the time",
                "parameters": {"type": "object"},
                "strict": False,
            },
        ],
        "metadata": {"session_id": "conv-1"},
        "extra_body": {"mirostat": 2},
    }
    kwargs = _chat_kwargs_from_model_args(model_args)
    assert kwargs["model"] == MODEL
    assert kwargs["stream"] is True
    assert kwargs["stream_options"] == {"include_usage": True}
    assert kwargs["max_tokens"] == 500
    assert kwargs["reasoning_effort"] == "low"
    assert kwargs["temperature"] == 0.5
    assert kwargs["user"] == "conv-1"
    assert kwargs["response_format"] == {
        "type": "json_schema",
        "json_schema": {
            "name": "answer",
            "schema": {"type": "object"},
            "strict": True,
        },
    }
    assert kwargs["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "GetTime",
                "description": "Get the time",
                "parameters": {"type": "object"},
                "strict": False,
            },
        }
    ]
    # Responses-only keys must not leak through.
    assert "store" not in kwargs
    assert "reasoning" not in kwargs
    assert "max_output_tokens" not in kwargs
    # Metadata rides in the raw body next to custom parameters.
    assert kwargs["extra_body"] == {"mirostat": 2, "metadata": {"session_id": "conv-1"}}


# ---------------------------------------------------------------------------
# Stream translation
# ---------------------------------------------------------------------------


async def test_stream_text_and_usage() -> None:
    events = await _collect(
        [
            _chunk(content="The sky"),
            _chunk(content=" is blue."),
            _usage_chunk(prompt=11, completion=7),
            _chunk(finish_reason="stop"),
        ]
    )
    types = [type(e) for e in events]
    assert types == [ResponseTextDeltaEvent, ResponseTextDeltaEvent, ResponseCompletedEvent]
    assert events[0].delta == "The sky"
    assert events[1].delta == " is blue."
    completed = events[2]
    assert completed.response.status == "completed"
    assert completed.response.usage is not None
    assert completed.response.usage.input_tokens == 11
    assert completed.response.usage.output_tokens == 7


async def test_stream_reasoning_content() -> None:
    events = await _collect(
        [
            _chunk(reasoning="thinking..."),
            _chunk(content="answer"),
            _chunk(finish_reason="stop"),
        ]
    )
    assert isinstance(events[0], ResponseReasoningSummaryTextDeltaEvent)
    assert events[0].delta == "thinking..."
    assert isinstance(events[1], ResponseTextDeltaEvent)


async def test_stream_tool_calls() -> None:
    events = await _collect(
        [
            _chunk(
                tool_calls=[
                    SimpleNamespace(
                        index=0,
                        id="call_1",
                        function=SimpleNamespace(name="GetTime", arguments=""),
                    )
                ]
            ),
            _chunk(
                tool_calls=[
                    SimpleNamespace(
                        index=0, function=SimpleNamespace(arguments='{"tim')
                    ),
                    SimpleNamespace(
                        index=0,
                        function=SimpleNamespace(arguments='ezone": "UTC"}'),
                    ),
                ]
            ),
            _chunk(finish_reason="tool_calls"),
        ]
    )
    assert isinstance(events[0], ResponseOutputItemAddedEvent)
    assert events[0].item.name == "GetTime"
    assert events[0].item.call_id == "call_1"
    assert isinstance(events[1], ResponseFunctionCallArgumentsDeltaEvent)
    assert isinstance(events[2], ResponseFunctionCallArgumentsDeltaEvent)
    done = events[3]
    assert isinstance(done, ResponseFunctionCallArgumentsDoneEvent)
    assert done.arguments == '{"timezone": "UTC"}'
    assert done.name == "GetTime"


async def test_stream_truncated_reported_incomplete() -> None:
    events = await _collect(
        [_chunk(content="cut off"), _chunk(finish_reason="length")]
    )
    assert isinstance(events[-1], ResponseIncompleteEvent)
    assert events[-1].response.incomplete_details.reason == "max_output_tokens"


# ---------------------------------------------------------------------------
# End-to-end: a profile speaking the chat dialect
# ---------------------------------------------------------------------------


async def _converse(hass: HomeAssistant, agent_id: str, text: str):
    return await conversation.async_converse(
        hass, text, None, Context(), agent_id=agent_id
    )


def _conversation_subentry(entry: MockConfigEntry):
    return next(
        s for s in entry.subentries.values() if s.subentry_type == "conversation"
    )


async def _set_chat_dialect(hass: HomeAssistant, entry: MockConfigEntry) -> None:
    subentry = _conversation_subentry(entry)
    hass.config_entries.async_update_subentry(
        entry,
        subentry,
        data={
            **subentry.data,
            CONF_CHAT_MODEL: MODEL,
            CONF_API_DIALECT: DIALECT_CHAT,
            # Local intents would answer "what time is it" in-process and
            # the model would never see the request; these tests are about
            # the wire.
            CONF_LOCAL_INTENTS_FIRST: False,
        },
    )
    await hass.config_entries.async_reload(entry.entry_id)


def _mock_chat_create(requests: list[list[SimpleNamespace]]):
    """Patch the chat completions endpoint; one chunk list per request.

    Captures the kwargs of every request for assertions on the follow-up.
    """
    calls: list[dict] = []

    async def fake_create(**kwargs):
        calls.append(kwargs)
        chunks = requests.pop(0)

        async def stream():
            for chunk in chunks:
                yield chunk

        return stream()

    patcher = patch(
        "openai.resources.chat.completions.AsyncCompletions.create",
        AsyncMock(side_effect=fake_create),
    )
    return patcher, calls


async def test_chat_dialect_plain_turn(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component,
) -> None:
    await _set_chat_dialect(hass, mock_config_entry)

    patcher, calls = _mock_chat_create(
        [
            [
                _chunk(content="Two "),
                _chunk(content="words."),
                _chunk(finish_reason="stop"),
            ]
        ]
    )
    with patcher:
        result = await _converse(hass, mock_config_entry.entry_id, "say two words")
    assert result.response.response_type is intent.IntentResponseType.ACTION_DONE
    assert result.response.speech["plain"]["speech"] == "Two words."
    # The request went to the chat shape: messages, not Responses input items.
    (kwargs,) = calls
    assert kwargs["stream"] is True
    assert kwargs["messages"][-1] == {"role": "user", "content": "say two words"}
    assert "input" not in kwargs


async def test_chat_dialect_tool_round_trip(
    hass: HomeAssistant,
    mock_config_entry_with_assist: MockConfigEntry,
    mock_init_component,
) -> None:
    await _set_chat_dialect(hass, mock_config_entry_with_assist)

    patcher, calls = _mock_chat_create(
        [
            [
                _chunk(
                    tool_calls=[
                        SimpleNamespace(
                            index=0,
                            id="call_1",
                            function=SimpleNamespace(name="GetTime", arguments="{}"),
                        )
                    ]
                ),
                _chunk(finish_reason="tool_calls"),
            ],
            [
                _chunk(content="It is noon."),
                _chunk(finish_reason="stop"),
            ],
        ]
    )
    with patcher:
        result = await _converse(hass, mock_config_entry_with_assist.entry_id, "what time is it")

    assert result.response.speech["plain"]["speech"] == "It is noon."
    assert len(calls) == 2
    # The follow-up carried the executed tool result in chat shape.
    followup = calls[1]["messages"]
    tool_msgs = [m for m in followup if m.get("role") == "tool"]
    assert tool_msgs and tool_msgs[0]["tool_call_id"] == "call_1"
    assistant_calls = [m for m in followup if m.get("tool_calls")]
    assert assistant_calls[0]["tool_calls"][0]["function"]["name"] == "GetTime"
