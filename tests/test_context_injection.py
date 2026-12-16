"""Context injection puts rendered facts into the request, not the history.

The injected block must land as its own role just before the final user
message (never in the chat log), only on live request turns, and never
when the profile has it off. A broken template is an error the user sees,
not silently-dropped context. Design adapted from
skye-harris/hass_local_openai_llm (Apache-2.0).
"""

from unittest.mock import AsyncMock

from homeassistant.components import conversation
from homeassistant.core import Context, HomeAssistant
from homeassistant.helpers import intent
from homeassistant.helpers import (
    area_registry as ar,
    device_registry as dr,
    floor_registry as fr,
)

from custom_components.local_openai_compatible.const import (
    CONF_CHAT_MODEL,
    CONF_CONTENT_INJECTION_METHOD,
    CONF_CONTEXT_INJECTION_TEMPLATE,
    CONTENT_INJECTION_GUARD,
    DOMAIN,
)

from pytest_homeassistant_custom_component.common import MockConfigEntry

from . import create_message_item  # noqa: TCH004 -- test helper from conftest package

MODEL = "gyro-m"


def _conversation_subentry(entry: MockConfigEntry):
    return next(
        s for s in entry.subentries.values() if s.subentry_type == "conversation"
    )


async def _set_chat_model(hass: HomeAssistant, entry: MockConfigEntry, *, extra=None):
    """Give the conversation profile a chat model (the layer sends no default),
    optionally with extra keys, and reload so the entity picks it up."""
    subentry = _conversation_subentry(entry)
    data = {**subentry.data, CONF_CHAT_MODEL: MODEL}
    if extra:
        data.update(extra)
    hass.config_entries.async_update_subentry(entry, subentry, data=data)
    await hass.config_entries.async_reload(entry.entry_id)


async def _converse(
    hass: HomeAssistant, entry_id: str, text: str, device_id: str | None = None
):
    return await conversation.async_converse(
        hass, text, None, Context(), agent_id=entry_id, device_id=device_id
    )


def _injected_items(mock_create_stream: AsyncMock) -> list[dict]:
    input_items = mock_create_stream.call_args.kwargs["input"]
    return [
        item
        for item in input_items
        if item.get("type") == "message"
        and CONTENT_INJECTION_GUARD in str(item.get("content", ""))
    ]


async def test_off_by_default_no_injection(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component,
    mock_create_stream: AsyncMock,
) -> None:
    await _set_chat_model(hass, mock_config_entry)
    mock_create_stream.return_value = [
        create_message_item(id="msg_A", text="Hello!", output_index=0)
    ]
    result = await _converse(hass, mock_config_entry.entry_id, "tell me a tale")
    assert result.response.response_type is intent.IntentResponseType.ACTION_DONE
    assert _injected_items(mock_create_stream) == []


async def test_injects_as_developer_before_the_user_turn(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component,
    mock_create_stream: AsyncMock,
) -> None:
    subentry = next(
        s
        for s in mock_config_entry.subentries.values()
        if s.subentry_type == "conversation"
    )
    hass.config_entries.async_update_subentry(
        mock_config_entry,
        subentry,
        data={
            **subentry.data,
            CONF_CONTENT_INJECTION_METHOD: "developer",
            CONF_CHAT_MODEL: MODEL,
        },
    )
    await hass.config_entries.async_reload(mock_config_entry.entry_id)

    mock_create_stream.return_value = [
        create_message_item(id="msg_A", text="Sure.", output_index=0)
    ]
    result = await _converse(
        hass, mock_config_entry.entry_id, "what should I wear today"
    )
    assert result.response.response_type is intent.IntentResponseType.ACTION_DONE

    input_items = mock_create_stream.call_args.kwargs["input"]
    injected = _injected_items(mock_create_stream)
    assert len(injected) == 1
    assert injected[0]["role"] == "developer"
    # The default template renders a real date/time.
    assert "current date and time" in injected[0]["content"]
    # The injected block sits directly before the user's message, whatever
    # else the chat log carries (system instructions etc.).
    roles = [item.get("role") for item in input_items]
    injected_index = next(
        i for i, item in enumerate(input_items) if id(item) == id(injected[0])
    )
    assert roles[injected_index + 1] == "user"


async def test_template_sees_area_and_floor_of_requesting_device(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component,
    mock_create_stream: AsyncMock,
) -> None:
    floor_reg = fr.async_get(hass)
    floor = floor_reg.async_create("Ground")
    area_reg = ar.async_get(hass)
    area = area_reg.async_create(name="Kitchen", floor_id=floor.floor_id)
    dev_reg = dr.async_get(hass)
    device = dev_reg.async_get_or_create(
        config_entry_id=mock_config_entry.entry_id,
        identifiers={("test", "satellite-1")},
    )
    dev_reg.async_update_device(device.id, area_id=area.id)

    subentry = next(
        s
        for s in mock_config_entry.subentries.values()
        if s.subentry_type == "conversation"
    )
    hass.config_entries.async_update_subentry(
        mock_config_entry,
        subentry,
        data={
            **subentry.data,
            CONF_CONTENT_INJECTION_METHOD: "user",
            CONF_CONTEXT_INJECTION_TEMPLATE: (
                "The user is speaking from {{ area.name }}, floor {{ floor.name }}."
            ),
            CONF_CHAT_MODEL: MODEL,
        },
    )
    await hass.config_entries.async_reload(mock_config_entry.entry_id)

    mock_create_stream.return_value = [
        create_message_item(id="msg_A", text="OK.", output_index=0)
    ]
    result = await _converse(
        hass,
        mock_config_entry.entry_id,
        "what should I wear today",
        device_id=device.id,
    )

    injected = _injected_items(mock_create_stream)
    assert len(injected) == 1
    assert injected[0]["role"] == "user"
    assert "Kitchen" in injected[0]["content"]
    assert "Ground" in injected[0]["content"]


async def test_broken_template_is_an_error_not_silently_dropped(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component,
    mock_create_stream: AsyncMock,
) -> None:
    subentry = next(
        s
        for s in mock_config_entry.subentries.values()
        if s.subentry_type == "conversation"
    )
    hass.config_entries.async_update_subentry(
        mock_config_entry,
        subentry,
        data={
            **subentry.data,
            CONF_CONTENT_INJECTION_METHOD: "assistant",
            CONF_CONTEXT_INJECTION_TEMPLATE: "{{ 1 +",
        },
    )
    await hass.config_entries.async_reload(mock_config_entry.entry_id)

    result = await _converse(hass, mock_config_entry.entry_id, "tell me a tale")
    assert result.response.response_type is intent.IntentResponseType.ERROR
    assert mock_create_stream.call_args is None  # request never went out


async def test_no_injection_when_last_item_is_not_user() -> None:
    """Mid-tool-loop requests must never be disturbed."""
    from custom_components.local_openai_compatible.entity import OpenAIBaseLLMEntity

    messages = [
        {"type": "message", "role": "user", "content": "hi"},
        {
            "type": "function_call",
            "id": "c1",
            "name": "x",
            "arguments": "{}",
            "call_id": "c1",
        },
    ]

    # Call the unbound method with a stub self; role check must short-circuit
    # before any template rendering.
    class _Stub:
        hass = None

    out = await OpenAIBaseLLMEntity._maybe_inject_context(
        _Stub(), messages, {"content_injection_method": "developer"}, None
    )
    assert out == messages
