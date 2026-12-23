"""Expose session data hands templates the whole request context.

With the toggle on, the injection and request-parameter templates see
``session`` (conversation id, user id, display name) and ``pipeline``
(the live run's event trail). The removed pass-user-id toggle maps to the
new one on read, and disappears from storage on the next save. Nothing is
sent on the wire automatically anymore: identity rides only where the
profile authors it.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock

from homeassistant.components import conversation
from homeassistant.core import Context, HomeAssistant
from homeassistant.data_entry_flow import FlowResultType
from homeassistant.helpers import intent

from pytest_homeassistant.common import MockConfigEntry

from custom_components.ha_assist_openai_compatible.const import (
    CONF_CHAT_MODEL,
    SECTION_CONTEXT_INJECTION,
    CONF_CONTENT_INJECTION_METHOD,
    CONF_CONTEXT_INJECTION_TEMPLATE,
    CONF_EXPOSE_SESSION_DATA,
    CONF_REQUEST_PARAMETERS,
    CONTENT_INJECTION_GUARD,
    _LEGACY_PASS_USER_ID,
    expose_session_enabled,
)
from custom_components.ha_assist_openai_compatible.entity import (
    OpenAIBaseLLMEntity,
    _PIPELINE_REGISTRY_KEY,
)

from . import create_message_item  # noqa: TCH004 -- test helper from conftest package

MODEL = "gyro-m"
USER_ID = "user-1"


def _conversation_subentry(entry: MockConfigEntry):
    return next(
        s for s in entry.subentries.values() if s.subentry_type == "conversation"
    )


async def _configure(
    hass: HomeAssistant, entry: MockConfigEntry, extra: dict
) -> None:
    subentry = _conversation_subentry(entry)
    hass.config_entries.async_update_subentry(
        entry,
        subentry,
        data={**subentry.data, CONF_CHAT_MODEL: MODEL, **extra},
    )
    await hass.config_entries.async_reload(entry.entry_id)


async def _converse_as_user(hass: HomeAssistant, entry_id: str, text: str):
    """A typed request from an authenticated user (the phone/browser case)."""
    return await conversation.async_converse(
        hass,
        text,
        "conv-42",
        Context(user_id=USER_ID),
        agent_id=entry_id,
        device_id=None,
    )


def _injected_content(mock_create_stream: AsyncMock) -> str:
    items = mock_create_stream.call_args.kwargs["input"]
    injected = [
        item
        for item in items
        if item.get("type") == "message"
        and CONTENT_INJECTION_GUARD in str(item.get("content", ""))
    ]
    assert len(injected) == 1
    return injected[0]["content"]


async def _mock_user_auth(hass: HomeAssistant) -> None:
    """Resolve the synthetic user id to a display name without real auth."""
    hass.auth.async_get_user = AsyncMock(
        return_value=SimpleNamespace(name="Tony")
    )


async def test_toggle_off_leaves_session_unavailable(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component,
    mock_create_stream: AsyncMock,
) -> None:
    await _mock_user_auth(hass)
    await _configure(
        hass,
        mock_config_entry,
        {
            CONF_CONTENT_INJECTION_METHOD: "developer",
            CONF_CONTEXT_INJECTION_TEMPLATE: (
                "Speaker: {{ session.user_name }}. End."
            ),
        },
    )
    mock_create_stream.return_value = [
        create_message_item(id="msg_A", text="Hi.", output_index=0)
    ]
    result = await _converse_as_user(hass, mock_config_entry.entry_id, "hello")
    assert result.response.response_type is intent.IntentResponseType.ACTION_DONE
    content = _injected_content(mock_create_stream)
    assert "Tony" not in content
    # No session on the wire either: metadata carries no user_id.
    metadata = mock_create_stream.call_args.kwargs.get("metadata") or {}
    assert "user_id" not in metadata


async def test_exposed_session_renders_name_and_id(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component,
    mock_create_stream: AsyncMock,
) -> None:
    await _mock_user_auth(hass)
    await _configure(
        hass,
        mock_config_entry,
        {
            CONF_EXPOSE_SESSION_DATA: True,
            CONF_CONTENT_INJECTION_METHOD: "developer",
            CONF_CONTEXT_INJECTION_TEMPLATE: (
                "Speaker {{ session.user_name }} on conversation {{ session.id }}."
            ),
        },
    )
    mock_create_stream.return_value = [
        create_message_item(id="msg_A", text="Hi.", output_index=0)
    ]
    result = await _converse_as_user(hass, mock_config_entry.entry_id, "hello")
    assert result.response.response_type is intent.IntentResponseType.ACTION_DONE
    content = _injected_content(mock_create_stream)
    assert "Speaker Tony on conversation conv-42." in content


async def test_legacy_pass_user_id_stays_exposed_until_saved(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component,
    mock_create_stream: AsyncMock,
) -> None:
    """A profile that passed the user before keeps its identity context."""
    await _mock_user_auth(hass)
    await _configure(
        hass,
        mock_config_entry,
        {
            _LEGACY_PASS_USER_ID: True,
            CONF_CONTENT_INJECTION_METHOD: "developer",
            CONF_CONTEXT_INJECTION_TEMPLATE: "Speaker: {{ session.user_name }}.",
        },
    )
    mock_create_stream.return_value = [
        create_message_item(id="msg_A", text="Hi.", output_index=0)
    ]
    result = await _converse_as_user(hass, mock_config_entry.entry_id, "hello")
    assert result.response.response_type is intent.IntentResponseType.ACTION_DONE
    assert "Speaker: Tony." in _injected_content(mock_create_stream)


async def test_exposed_session_can_author_identity_onto_the_wire(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component,
    mock_create_stream: AsyncMock,
) -> None:
    """Request parameters render with the same session object, so metadata
    is written by the profile, not by a toggle."""
    await _mock_user_auth(hass)
    await _configure(
        hass,
        mock_config_entry,
        {
            CONF_EXPOSE_SESSION_DATA: True,
            CONF_REQUEST_PARAMETERS: 'metadata:\n  user_id: "{{ session.user_id }}"\n',
        },
    )
    mock_create_stream.return_value = [
        create_message_item(id="msg_A", text="Hi.", output_index=0)
    ]
    result = await _converse_as_user(hass, mock_config_entry.entry_id, "hello")
    assert result.response.response_type is intent.IntentResponseType.ACTION_DONE
    metadata = mock_create_stream.call_args.kwargs["metadata"]
    assert metadata["user_id"] == USER_ID


# --- pipeline context (unit-level: the registry is core runtime plumbing) ---


def _fake_registry(conversation_id: str):
    """A pipeline run whose run-start carries the given conversation id."""
    pipeline = SimpleNamespace(id="pipe-1", name="Living Room")
    run = SimpleNamespace(id="run-9", pipeline=pipeline, language="en")
    events = [
        SimpleNamespace(
            type="run-start",
            data={"conversation_id": conversation_id, "device_id": None},
            timestamp=1.0,
        ),
        SimpleNamespace(
            type="stt-start",
            data={"engine": "stt.voicepipe"},
            timestamp=2.0,
        ),
    ]
    debug = SimpleNamespace(events=events)
    return SimpleNamespace(
        pipeline_runs=SimpleNamespace(_pipeline_runs={"pipe-1": {"run-9": run}}),
        pipeline_debug={"pipe-1": {"run-9": debug}},
    )


class _Stub:
    _current_conversation_id = None

    def __init__(self, data):
        self.hass = SimpleNamespace(data=data)


def test_pipeline_context_found_by_conversation_id() -> None:
    stub = _Stub({_PIPELINE_REGISTRY_KEY: _fake_registry("conv-42")})
    user_input = SimpleNamespace(conversation_id="conv-42")
    ctx = OpenAIBaseLLMEntity._pipeline_context(stub, user_input)
    assert ctx is not None
    assert ctx["run_id"] == "run-9"
    assert ctx["pipeline"] == {"id": "pipe-1", "name": "Living Room"}
    engines = [
        event["data"]["engine"]
        for event in ctx["events"]
        if event["type"] == "stt-start"
    ]
    assert engines == ["stt.voicepipe"]


def test_pipeline_context_is_none_without_a_matching_run() -> None:
    stub = _Stub({_PIPELINE_REGISTRY_KEY: _fake_registry("other-conv")})
    user_input = SimpleNamespace(conversation_id="conv-42")
    assert OpenAIBaseLLMEntity._pipeline_context(stub, user_input) is None


def test_pipeline_context_fails_open_without_the_registry() -> None:
    stub = _Stub({})
    user_input = SimpleNamespace(conversation_id="conv-42")
    assert OpenAIBaseLLMEntity._pipeline_context(stub, user_input) is None


def test_expose_session_enabled_legacy_mapping() -> None:
    assert expose_session_enabled({}) is False
    assert expose_session_enabled({CONF_EXPOSE_SESSION_DATA: True}) is True
    assert expose_session_enabled({_LEGACY_PASS_USER_ID: True}) is True
    # An explicit off wins over nothing else set.
    assert expose_session_enabled({CONF_EXPOSE_SESSION_DATA: False}) is False


async def _advance_to_turn(hass: HomeAssistant, flow):
    """Walk the wizard (every field defaults) to the step carrying the
    Context injection section — where exposure now lives."""
    while flow["type"] is FlowResultType.FORM:
        keys = [str(k) for k in flow["data_schema"].schema]
        if SECTION_CONTEXT_INJECTION in keys:
            return flow
        flow = await hass.config_entries.subentries.async_configure(
            flow["flow_id"], {}
        )
        await hass.async_block_till_done()
    raise AssertionError("never reached the turn-settings step")


async def _save_identity(
    hass: HomeAssistant,
    entry: MockConfigEntry,
    submit: dict,
):
    subentry = _conversation_subentry(entry)
    flow = await entry.start_subentry_reconfigure_flow(hass, subentry.subentry_id)
    flow = await _advance_to_turn(hass, flow)
    result = await hass.config_entries.subentries.async_configure(
        flow["flow_id"], submit
    )
    await hass.async_block_till_done()
    # Finish the wizard (tools/reasoning steps carry stored defaults).
    while result["type"] is FlowResultType.FORM:
        result = await hass.config_entries.subentries.async_configure(
            result["flow_id"], {}
        )
        await hass.async_block_till_done()
    return result


async def test_saving_drops_the_legacy_key_for_good(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component,
) -> None:
    """Once the profile is saved, pass_user_id must leave storage: it maps
    to exposure on read, so a stored true would make off unreachable."""
    subentry = _conversation_subentry(mock_config_entry)
    hass.config_entries.async_update_subentry(
        mock_config_entry,
        subentry,
        data={**subentry.data, _LEGACY_PASS_USER_ID: True},
    )
    result = await _save_identity(
        hass, mock_config_entry, {SECTION_CONTEXT_INJECTION: {CONF_EXPOSE_SESSION_DATA: False}}
    )
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "reconfigure_successful"
    assert _LEGACY_PASS_USER_ID not in subentry.data
    assert CONF_EXPOSE_SESSION_DATA not in subentry.data


async def test_saving_exposes_and_drops_legacy(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component,
) -> None:
    subentry = _conversation_subentry(mock_config_entry)
    hass.config_entries.async_update_subentry(
        mock_config_entry,
        subentry,
        data={**subentry.data, _LEGACY_PASS_USER_ID: True},
    )
    result = await _save_identity(
        hass, mock_config_entry, {SECTION_CONTEXT_INJECTION: {CONF_EXPOSE_SESSION_DATA: True}}
    )
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "reconfigure_successful"
    assert subentry.data[CONF_EXPOSE_SESSION_DATA] is True
    assert _LEGACY_PASS_USER_ID not in subentry.data
