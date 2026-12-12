"""Hard cap on tool-loop iterations (CONF_MAX_TOOL_CALLS).

The prompt asks the model to be frugal with tools; the cap enforces it
regardless. When the loop exhausts, the model gets one final tool-free
request and reports the stop in its own words — these tests pin both the
limit and that final request.
"""

from collections.abc import Generator
from unittest.mock import AsyncMock

import pytest
from homeassistant.components import conversation
from homeassistant.core import Context, HomeAssistant
from homeassistant.helpers import intent

from . import create_function_tool_call_item, create_message_item
from custom_components.local_openai_compatible.const import (
    CONF_CHAT_MODEL,
    CONF_MAX_TOOL_CALLS,
)
from custom_components.local_openai_compatible.entity import MAX_TOOL_ITERATIONS
from pytest_homeassistant_custom_component.common import MockConfigEntry

MODEL = "gyro-m"

FINAL_TEXT = "I ran out of tool calls, sorry!"


def tool_rounds(count: int) -> list[tuple]:
    """Tool-only rounds: a model that never gets to an answer."""
    return [
        tuple(
            create_function_tool_call_item(
                id=f"fc_loop_{i}",
                arguments="{}",
                call_id=f"call_loop_{i}",
                name="test_tool",
                output_index=0,
            )
        )
        for i in range(count)
    ]


def final_round() -> tuple:
    """The tool-free final request answered in the model's own words."""
    return tuple(create_message_item(id="msg_final", text=FINAL_TEXT, output_index=0))


def rounds_for_cap(cap: int) -> list[tuple]:
    """Exactly `cap` tool rounds, then the answer to the final request."""
    return [*tool_rounds(cap), final_round()]


@pytest.fixture(autouse=True)
def auto_enable_custom_integrations(
    enable_custom_integrations: None,
) -> Generator[None, None, None]:
    """Enable custom integrations defined in the test dir."""
    yield


@pytest.fixture
def mock_create_stream_never_stops(
    mock_create_stream: AsyncMock,
) -> AsyncMock:
    """Tool calls forever, until the tool-free final request."""
    mock_create_stream.return_value = rounds_for_cap(MAX_TOOL_ITERATIONS)
    return mock_create_stream


async def _converse(hass: HomeAssistant, entry: MockConfigEntry):
    return await conversation.async_converse(
        hass,
        "turn everything on",
        "mock-conversation-id",
        Context(),
        agent_id=entry.entry_id,
    )


async def _prepare_profile(hass: HomeAssistant, entry: MockConfigEntry, *, extra=None):
    """Point the conversation profile at a chat model (the layer sends no
    default), optionally add profile keys, and reload so the entity sees it."""
    subentry = next(iter(entry.subentries.values()))
    data = {**subentry.data, CONF_CHAT_MODEL: MODEL}
    if extra:
        data.update(extra)
    hass.config_entries.async_update_subentry(entry, subentry, data=data)
    await hass.config_entries.async_reload(entry.entry_id)


def budget_lines(mock_create: AsyncMock) -> list[str]:
    """System messages telling the model its tool budget, from call 1."""
    first_input = mock_create.mock_calls[0][2]["input"]
    return [
        item["content"]
        for item in first_input
        if item.get("role") == "system" and "Tool budget:" in str(item.get("content"))
    ]


async def test_default_cap_stops_the_loop(
    hass: HomeAssistant,
    mock_config_entry_with_assist: MockConfigEntry,
    mock_init_component,
    mock_create_stream_never_stops: AsyncMock,
) -> None:
    """Without a profile override, the built-in default caps the loop."""
    await _prepare_profile(hass, mock_config_entry_with_assist)
    result = await _converse(hass, mock_config_entry_with_assist)

    # cap tool rounds + one final tool-free request
    assert mock_create_stream_never_stops.call_count == MAX_TOOL_ITERATIONS + 1
    assert result.response.response_type is intent.IntentResponseType.ACTION_DONE
    assert result.response.speech["plain"]["speech"] == FINAL_TEXT
    # The model is told the budget, matching the cap. It is merged into the
    # single system message — persona keeps its leading position, the budget
    # sits at the tail — not sent as a second head item that
    # single-instruction templates (gpt-oss Harmony) would silently drop the
    # real instructions for.
    lines = budget_lines(mock_create_stream_never_stops)
    assert len(lines) == 1
    assert lines[0].startswith("You are a voice assistant")
    assert lines[0].endswith(
        f"Tool budget: you may make at most {MAX_TOOL_ITERATIONS} consecutive "
        "rounds of tool calls in this request; all tool calls made in one "
        "reply count as one round. Plan accordingly and give your final "
        "answer before reaching the limit."
    )
    # The final request carried no tools: the model cannot call more.
    final_call = mock_create_stream_never_stops.mock_calls[-1][2]
    assert "tools" not in final_call
    assert "tool_choice" not in final_call


async def test_profile_cap_overrides_default(
    hass: HomeAssistant,
    mock_config_entry_with_assist: MockConfigEntry,
    mock_init_component,
    mock_create_stream: AsyncMock,
) -> None:
    """A subentry option lowers the ceiling for a chatty agent."""
    mock_create_stream.return_value = rounds_for_cap(2)
    # NumberSelector stores floats — the cap must survive that. The profile also
    # needs a chat model: the layer sends no default.
    await _prepare_profile(
        hass,
        mock_config_entry_with_assist,
        extra={CONF_MAX_TOOL_CALLS: 2.0},
    )

    result = await _converse(hass, mock_config_entry_with_assist)

    # 2 tool rounds + one final tool-free request
    assert mock_create_stream.call_count == 3
    assert result.response.speech["plain"]["speech"] == FINAL_TEXT
    # The lowered budget is what the model was told.
    assert "at most 2 consecutive rounds" in budget_lines(mock_create_stream)[0]
