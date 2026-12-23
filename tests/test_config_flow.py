"""Test the OpenAI Conversation config flow."""

from unittest.mock import AsyncMock, patch

import httpx
from openai import APIConnectionError, AuthenticationError, BadRequestError
from openai.types.responses import Response, ResponseOutputMessage, ResponseOutputText
import pytest

from .conftest import TEST_BASE_URL
from . import field_marker

from homeassistant import config_entries
from custom_components.ha_assist_openai_compatible.const import (
    CONF_BASE_URL,
    CONF_CHAT_MODEL,
    CONF_CUSTOM_HEADERS,
    CONF_API_DIALECT,
    CONF_IMAGE_MODEL,
    CONF_MAX_TOOL_CALLS,
    CONF_MAX_TOKENS,
    CONF_REASONING_EFFORT,
    CONF_REQUEST_PARAMETERS,
    CONF_TEMPERATURE,
    CONF_TOP_P,
    CONF_TTS_SPEED,
    CONF_TTS_STREAM_AUDIO,
    CONF_TTS_STREAM_SENTENCES,
    CONF_TTS_VOICES,
    DIALECT_CHAT,
    DIALECT_RESPONSES,
    DEFAULT_AI_TASK_NAME,
    DEFAULT_CONVERSATION_NAME,
    DEFAULT_STT_NAME,
    DEFAULT_TTS_NAME,
    DOMAIN,
    RECOMMENDED_AI_TASK_OPTIONS,
    RECOMMENDED_MAX_TOKENS,
    RECOMMENDED_STT_OPTIONS,
    RECOMMENDED_TTS_OPTIONS,
    REASONING_EFFORT_OPTIONS,
    UI_USE_SERVER_DEFAULTS,
    _LEGACY_PASS_USER_ID,
    _LEGACY_RECOMMENDED,
)
from homeassistant.const import CONF_API_KEY, CONF_LLM_HASS_API, CONF_PROMPT
from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import FlowResultType

from pytest_homeassistant.common import MockConfigEntry


async def test_form(hass: HomeAssistant) -> None:
    """Test we get the form."""
    # Pretend we already set up a config entry.
    hass.config.components.add("ha_assist_openai_compatible")
    MockConfigEntry(
        domain=DOMAIN,
        state=config_entries.ConfigEntryState.LOADED,
    ).add_to_hass(hass)

    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )
    assert result["type"] is FlowResultType.FORM
    assert result["errors"] == {}

    with (
        patch(
            "custom_components.ha_assist_openai_compatible.config_flow.openai.resources.models.AsyncModels.list",
            new_callable=AsyncMock,
        ),
        patch(
            "custom_components.ha_assist_openai_compatible.async_setup_entry",
            return_value=True,
        ) as mock_setup_entry,
    ):
        result2 = await hass.config_entries.flow.async_configure(
            result["flow_id"],
            {
                "api_key": "bla",
                CONF_BASE_URL: TEST_BASE_URL,
            },
        )
        await hass.async_block_till_done()

    assert result2["type"] is FlowResultType.CREATE_ENTRY
    assert result2["data"] == {
        "api_key": "bla",
        CONF_BASE_URL: TEST_BASE_URL,
    }
    assert result2["options"] == {}
    # Setup creates the provider only. Entities are added afterwards, one per
    # type and model, so nothing here is guessed on the user's behalf.
    assert list(result2["subentries"]) == []
    assert result2["title"] == "api.openai.com"
    assert result2["version"] == 2
    assert result2["minor_version"] == 10
    assert len(mock_setup_entry.mock_calls) == 1


async def test_duplicate_entry_is_allowed(hass: HomeAssistant) -> None:
    """Several entries may point at one provider.

    An already_configured abort on matching url+key would block legitimate
    setups: one entry per provider-side key, or a second entry against the
    same server. This integration does not abort -- see async_step_user.
    """
    # Pinned to the current version: the v1 -> v2 migration collapses multiple
    # entries, which would remove one and mask what this test is checking.
    MockConfigEntry(
        domain=DOMAIN,
        data={CONF_API_KEY: "bla", CONF_BASE_URL: TEST_BASE_URL},
        version=2,
        minor_version=8,
    ).add_to_hass(hass)

    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )
    assert result["type"] is FlowResultType.FORM
    assert not result["errors"]

    with (
        patch(
            "custom_components.ha_assist_openai_compatible.config_flow.openai.resources.models.AsyncModels.list",
            new_callable=AsyncMock,
        ),
        patch(
            "custom_components.ha_assist_openai_compatible.async_setup_entry",
            return_value=True,
        ),
    ):
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"],
            {
                CONF_API_KEY: "bla",
                CONF_BASE_URL: TEST_BASE_URL,
            },
        )
        await hass.async_block_till_done()

    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert len(hass.config_entries.async_entries(DOMAIN)) == 2


async def test_creating_conversation_subentry(
    hass: HomeAssistant,
    mock_init_component: None,
    mock_config_entry: MockConfigEntry,
) -> None:
    """Test creating a conversation subentry.

    The recommended shortcut is gone: the wizard always walks all four
    screens, and the final save drops the retired keys.
    """
    mock_config_entry.add_to_hass(hass)

    result = await hass.config_entries.subentries.async_init(
        (mock_config_entry.entry_id, "conversation"),
        context={"source": config_entries.SOURCE_USER},
    )

    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "init"
    assert not result["errors"]

    # First screen: name and persona. The tool surface (llm_hass_api) and
    # the output cap ride later screens.
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"],
        {"name": "My Custom Agent", CONF_PROMPT: "You are a test agent."},
    )
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "turn_settings"

    # Turn settings untouched: server defaults, no injection.
    result = await hass.config_entries.subentries.async_configure(result["flow_id"], {})
    assert result["step_id"] == "tools_settings"

    # Tools screen: the Home Assistant tool surface.
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"], {CONF_LLM_HASS_API: ["assist"]}
    )
    assert result["step_id"] == "reasoning_settings"

    # Reasoning screen untouched.
    result = await hass.config_entries.subentries.async_configure(result["flow_id"], {})
    await hass.async_block_till_done()

    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert result["title"] == "My Custom Agent"
    assert result["data"][CONF_LLM_HASS_API] == ["assist"]
    assert result["data"][CONF_PROMPT] == "You are a test agent."
    assert result["data"][CONF_CHAT_MODEL] == ""
    assert result["data"][CONF_MAX_TOKENS] == RECOMMENDED_MAX_TOKENS
    assert _LEGACY_RECOMMENDED not in result["data"]
    assert _LEGACY_PASS_USER_ID not in result["data"]


async def test_creating_conversation_subentry_not_loaded(
    hass: HomeAssistant,
    mock_init_component,
    mock_config_entry: MockConfigEntry,
) -> None:
    """Test creating a conversation subentry when entry is not loaded."""
    await hass.config_entries.async_unload(mock_config_entry.entry_id)
    with patch(
        "custom_components.ha_assist_openai_compatible.config_flow.openai.resources.models.AsyncModels.list",
        new_callable=AsyncMock,
        return_value=[],
    ):
        result = await hass.config_entries.subentries.async_init(
            (mock_config_entry.entry_id, "conversation"),
            context={"source": config_entries.SOURCE_USER},
        )

    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "entry_not_loaded"


async def test_subentry_wizard_always_walks_and_clears_legacy_keys(
    hass: HomeAssistant, mock_config_entry, mock_init_component
) -> None:
    """The recommended shortcut is gone; the wizard always walks.

    Retired keys leave storage on the final save whatever the submitted
    form carries: the cleanup pops run unconditionally on the last step.
    """
    subentry = next(iter(mock_config_entry.subentries.values()))
    hass.config_entries.async_update_subentry(
        mock_config_entry,
        subentry,
        data={**subentry.data, _LEGACY_RECOMMENDED: True, _LEGACY_PASS_USER_ID: True},
    )
    await hass.async_block_till_done()
    subentry_flow = await mock_config_entry.start_subentry_reconfigure_flow(
        hass, subentry.subentry_id
    )
    flow = await hass.config_entries.subentries.async_configure(
        subentry_flow["flow_id"],
        {CONF_PROMPT: "Speak like a pirate"},
    )
    assert flow["type"] is FlowResultType.FORM
    assert flow["step_id"] == "turn_settings"
    flow = await hass.config_entries.subentries.async_configure(flow["flow_id"], {})
    assert flow["step_id"] == "tools_settings"
    flow = await hass.config_entries.subentries.async_configure(flow["flow_id"], {})
    assert flow["step_id"] == "reasoning_settings"
    flow = await hass.config_entries.subentries.async_configure(flow["flow_id"], {})
    await hass.async_block_till_done()
    assert flow["type"] is FlowResultType.ABORT
    assert flow["reason"] == "reconfigure_successful"
    assert subentry.data[CONF_PROMPT] == "Speak like a pirate"
    assert _LEGACY_RECOMMENDED not in subentry.data
    assert _LEGACY_PASS_USER_ID not in subentry.data


@pytest.mark.parametrize(
    ("side_effect", "error"),
    [
        (APIConnectionError(request=httpx.Request("POST", "https://example.test/v1/responses")), "cannot_connect"),
        (
            AuthenticationError(
                response=httpx.Response(401, request=httpx.Request("GET", "https://example.test/v1/models")),
                body=None,
                message=None,
            ),
            "invalid_auth",
        ),
        (
            BadRequestError(
                response=httpx.Response(401, request=httpx.Request("GET", "https://example.test/v1/models")),
                body=None,
                message=None,
            ),
            "unknown",
        ),
    ],
)
async def test_form_invalid_auth(hass: HomeAssistant, side_effect, error) -> None:
    """Test we handle invalid auth."""
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )

    with patch(
        "custom_components.ha_assist_openai_compatible.config_flow.openai.resources.models.AsyncModels.list",
        new_callable=AsyncMock,
        side_effect=side_effect,
    ):
        result2 = await hass.config_entries.flow.async_configure(
            result["flow_id"],
            {
                "api_key": "bla",
                CONF_BASE_URL: TEST_BASE_URL,
            },
        )

    assert result2["type"] is FlowResultType.FORM
    assert result2["errors"] == {"base": error}


async def test_form_credentials_in_base_url(hass: HomeAssistant) -> None:
    """A base_url with embedded credentials must be rejected, not accepted."""
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )

    result2 = await hass.config_entries.flow.async_configure(
        result["flow_id"],
        {
            CONF_BASE_URL: "https://user:secret@192.0.2.10:4000/v1",
            "api_key": "bla",
        },
    )

    assert result2["type"] is FlowResultType.FORM
    assert result2["errors"] == {"base": "credentials_in_url"}


async def test_creating_ai_task_subentry(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component,
) -> None:
    """Test creating an AI task subentry.

    The wizard always walks: init -> turn settings -> reasoning settings.
    """
    old_subentries = set(mock_config_entry.subentries)
    # Original conversation + ai_task + stt + tts
    assert len(mock_config_entry.subentries) == 4

    result = await hass.config_entries.subentries.async_init(
        (mock_config_entry.entry_id, "ai_task_data"),
        context={"source": config_entries.SOURCE_USER},
    )

    assert result.get("type") is FlowResultType.FORM
    assert result.get("step_id") == "init"
    assert not result.get("errors")

    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"],
        {"name": "Custom AI Task"},
    )
    assert result.get("type") is FlowResultType.FORM
    assert result.get("step_id") == "turn_settings"

    result = await hass.config_entries.subentries.async_configure(result["flow_id"], {})
    assert result.get("step_id") == "reasoning_settings"

    result = await hass.config_entries.subentries.async_configure(result["flow_id"], {})
    await hass.async_block_till_done()

    assert result.get("type") is FlowResultType.CREATE_ENTRY
    assert result.get("title") == "Custom AI Task"
    assert result.get("data") == {
        CONF_CHAT_MODEL: "",
        CONF_MAX_TOKENS: RECOMMENDED_MAX_TOKENS,
    }

    assert (
        len(mock_config_entry.subentries) == 5
    )  # Original conversation + stt + tts + ai_task + new ai_task

    new_subentry_id = list(set(mock_config_entry.subentries) - old_subentries)[0]
    new_subentry = mock_config_entry.subentries[new_subentry_id]
    assert new_subentry.subentry_type == "ai_task_data"
    assert new_subentry.title == "Custom AI Task"


async def test_ai_task_subentry_not_loaded(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
) -> None:
    """Test creating an AI task subentry when entry is not loaded."""
    # Don't call mock_init_component to simulate not loaded state
    result = await hass.config_entries.subentries.async_init(
        (mock_config_entry.entry_id, "ai_task_data"),
        context={"source": config_entries.SOURCE_USER},
    )

    assert result.get("type") is FlowResultType.ABORT
    assert result.get("reason") == "entry_not_loaded"


async def test_creating_ai_task_subentry_additional(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component,
) -> None:
    """Test creating an AI task subentry with additional settings."""
    result = await hass.config_entries.subentries.async_init(
        (mock_config_entry.entry_id, "ai_task_data"),
        context={"source": config_entries.SOURCE_USER},
    )

    assert result.get("type") is FlowResultType.FORM
    assert result.get("step_id") == "init"

    # First screen: name, model and the output cap ride together.
    result2 = await hass.config_entries.subentries.async_configure(
        result["flow_id"],
        {
            "name": "Advanced AI Task",
            CONF_CHAT_MODEL: "gpt-4o",
            CONF_MAX_TOKENS: 200,
        },
    )

    assert result2.get("type") is FlowResultType.FORM
    assert result2.get("step_id") == "turn_settings"

    # Turn settings: the checkbox is unticked so the typed sampling values
    # store verbatim, even ones equal to the API defaults.
    result3 = await hass.config_entries.subentries.async_configure(
        result["flow_id"],
        {
            UI_USE_SERVER_DEFAULTS: False,
            CONF_TEMPERATURE: 0.5,
            CONF_TOP_P: 0.9,
        },
    )

    assert result3.get("type") is FlowResultType.FORM
    assert result3.get("step_id") == "reasoning_settings"

    # Reasoning settings.
    result4 = await hass.config_entries.subentries.async_configure(
        result["flow_id"],
        {
            CONF_REASONING_EFFORT: "low",
        },
    )

    assert result4.get("type") is FlowResultType.CREATE_ENTRY
    assert result4.get("title") == "Advanced AI Task"
    assert result4.get("data") == {
        CONF_CHAT_MODEL: "gpt-4o",
        CONF_MAX_TOKENS: 200,
        CONF_TEMPERATURE: 0.5,
        CONF_TOP_P: 0.9,
        CONF_REASONING_EFFORT: "low",
    }


async def test_creating_stt_subentry(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component,
) -> None:
    """Test creating a STT subentry."""
    old_subentries = set(mock_config_entry.subentries)
    # Original conversation + ai_task + stt + tts
    assert len(mock_config_entry.subentries) == 4

    result = await hass.config_entries.subentries.async_init(
        (mock_config_entry.entry_id, "stt"),
        context={"source": config_entries.SOURCE_USER},
    )

    assert result.get("type") is FlowResultType.FORM
    assert result.get("step_id") == "init"
    assert not result.get("errors")

    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"],
        {
            "name": "Custom STT",
            CONF_PROMPT: (
                "Umm, let me think like, hmm\u2026 Okay,"
                " here’s what I’m, like, thinking."
            ),
            CONF_CHAT_MODEL: "gpt-4o-transcribe",
        },
    )

    assert result.get("type") is FlowResultType.CREATE_ENTRY
    assert result.get("title") == "Custom STT"
    assert result.get("data") == {
        CONF_PROMPT: (
            "Umm, let me think like, hmm\u2026 Okay, here’s what I’m, like, thinking."
        ),
        CONF_CHAT_MODEL: "gpt-4o-transcribe",
    }

    assert (
        len(mock_config_entry.subentries) == 5
    )  # Original conversation + ai_task + tts + original stt + new stt

    new_subentry_id = list(set(mock_config_entry.subentries) - old_subentries)[0]
    new_subentry = mock_config_entry.subentries[new_subentry_id]
    assert new_subentry.subentry_type == "stt"
    assert new_subentry.title == "Custom STT"


async def test_stt_subentry_not_loaded(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
) -> None:
    """Test creating a STT subentry when entry is not loaded."""
    # Don't call mock_init_component to simulate not loaded state
    result = await hass.config_entries.subentries.async_init(
        (mock_config_entry.entry_id, "stt"),
        context={"source": config_entries.SOURCE_USER},
    )

    assert result.get("type") is FlowResultType.ABORT
    assert result.get("reason") == "entry_not_loaded"


async def test_stt_reconfigure(
    hass: HomeAssistant, mock_config_entry, mock_init_component
) -> None:
    """Test reconfiguring the STT subentry updates prompt and chat model."""
    subentry = [
        s for s in mock_config_entry.subentries.values() if s.subentry_type == "stt"
    ][0]
    subentry_flow = await mock_config_entry.start_subentry_reconfigure_flow(
        hass, subentry.subentry_id
    )
    options = await hass.config_entries.subentries.async_configure(
        subentry_flow["flow_id"],
        {
            "prompt": "This is a conversation about smart pirate ships.",
            "chat_model": "gpt-4o-mini-transcribe-2025-12-15",
        },
    )
    await hass.async_block_till_done()
    assert options["type"] is FlowResultType.ABORT
    assert options["reason"] == "reconfigure_successful"
    assert subentry.data["prompt"] == "This is a conversation about smart pirate ships."
    assert subentry.data["chat_model"] == "gpt-4o-mini-transcribe-2025-12-15"


async def test_creating_tts_subentry(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component,
) -> None:
    """Test creating a TTS subentry."""
    old_subentries = set(mock_config_entry.subentries)
    # Original conversation + ai_task + stt + tts
    assert len(mock_config_entry.subentries) == 4

    with patch(
        "custom_components.ha_assist_openai_compatible.config_flow.async_fetch_voices",
        new_callable=AsyncMock,
        return_value=None,
    ):
        result = await hass.config_entries.subentries.async_init(
            (mock_config_entry.entry_id, "tts"),
            context={"source": config_entries.SOURCE_USER},
        )

        assert result.get("type") is FlowResultType.FORM
        assert result.get("step_id") == "init"
        assert not result.get("errors")

        result = await hass.config_entries.subentries.async_configure(
            result["flow_id"],
            {
                "name": "Custom TTS",
                CONF_PROMPT: "Speak like a drunk pirate",
                CONF_TTS_SPEED: 0.85,
            },
        )

    assert result.get("type") is FlowResultType.CREATE_ENTRY
    assert result.get("title") == "Custom TTS"
    assert result.get("data") == {
        CONF_PROMPT: "Speak like a drunk pirate",
        CONF_TTS_SPEED: 0.85,
        CONF_CHAT_MODEL: "",
        # The latency switches default on; the flow materializes them so a
        # profile's stored config states its behavior explicitly.
        CONF_TTS_STREAM_AUDIO: True,
        CONF_TTS_STREAM_SENTENCES: True,
    }

    assert (
        len(mock_config_entry.subentries) == 5
    )  # Original conversation + ai_task + stt + tts + new tts

    new_subentry_id = list(set(mock_config_entry.subentries) - old_subentries)[0]
    new_subentry = mock_config_entry.subentries[new_subentry_id]
    assert new_subentry.subentry_type == "tts"
    assert new_subentry.title == "Custom TTS"


async def test_tts_subentry_not_loaded(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
) -> None:
    """Test creating a TTS subentry when entry is not loaded."""
    # Don't call mock_init_component to simulate not loaded state
    result = await hass.config_entries.subentries.async_init(
        (mock_config_entry.entry_id, "tts"),
        context={"source": config_entries.SOURCE_USER},
    )

    assert result.get("type") is FlowResultType.ABORT
    assert result.get("reason") == "entry_not_loaded"


async def test_tts_reconfigure(
    hass: HomeAssistant, mock_config_entry, mock_init_component
) -> None:
    """Test the tts subentry reconfigure flow."""
    subentry = [
        s for s in mock_config_entry.subentries.values() if s.subentry_type == "tts"
    ][0]
    with patch(
        "custom_components.ha_assist_openai_compatible.config_flow.async_fetch_voices",
        new_callable=AsyncMock,
        return_value=None,
    ):
        subentry_flow = await mock_config_entry.start_subentry_reconfigure_flow(
            hass, subentry.subentry_id
        )
        options = await hass.config_entries.subentries.async_configure(
            subentry_flow["flow_id"],
            {
                "prompt": "Speak like a pirate",
                "tts_speed": 0.5,
            },
        )
        await hass.async_block_till_done()
    assert options["type"] is FlowResultType.ABORT
    assert options["reason"] == "reconfigure_successful"
    assert subentry.data["prompt"] == "Speak like a pirate"
    assert subentry.data["tts_speed"] == 0.5


async def test_creating_tts_subentry_captures_voice_registry(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component,
) -> None:
    """The voice registry comes from the endpoint, not from OpenAI's list."""
    old_subentries = set(mock_config_entry.subentries)

    with patch(
        "custom_components.ha_assist_openai_compatible.config_flow.async_fetch_voices",
        new_callable=AsyncMock,
        return_value=["janet", "jinx", "zara"],
    ) as mock_fetch_voices:
        result = await hass.config_entries.subentries.async_init(
            (mock_config_entry.entry_id, "tts"),
            context={"source": config_entries.SOURCE_USER},
        )
        assert result.get("type") is FlowResultType.FORM

        result = await hass.config_entries.subentries.async_configure(
            result["flow_id"],
            {
                "name": "Janet TTS",
                CONF_CHAT_MODEL: "qwen3-tts-clone",
            },
        )

    assert result.get("type") is FlowResultType.CREATE_ENTRY
    assert result.get("data")[CONF_CHAT_MODEL] == "qwen3-tts-clone"
    assert result.get("data")[CONF_TTS_VOICES] == ["janet", "jinx", "zara"]

    mock_fetch_voices.assert_awaited_once()
    assert mock_fetch_voices.await_args is not None
    assert mock_fetch_voices.await_args.args[1] == "qwen3-tts-clone"

    new_subentry_id = list(set(mock_config_entry.subentries) - old_subentries)[0]
    assert mock_config_entry.subentries[new_subentry_id].data[CONF_TTS_VOICES] == [
        "janet",
        "jinx",
        "zara",
    ]


async def test_tts_reconfigure_refreshes_voice_registry(
    hass: HomeAssistant, mock_config_entry, mock_init_component
) -> None:
    """Reconfigure re-asks the endpoint, so a newly cloned voice appears."""
    subentry = [
        s for s in mock_config_entry.subentries.values() if s.subentry_type == "tts"
    ][0]
    hass.config_entries.async_update_subentry(
        mock_config_entry,
        subentry,
        data={**RECOMMENDED_TTS_OPTIONS, CONF_TTS_VOICES: ["zara"]},
    )
    # The flow refuses to start while the entry is still loading; let the
    # update settle before opening it, rather than racing the setup.
    await hass.async_block_till_done()

    with patch(
        "custom_components.ha_assist_openai_compatible.config_flow.async_fetch_voices",
        new_callable=AsyncMock,
        return_value=["janet", "jinx", "zara"],
    ):
        subentry_flow = await mock_config_entry.start_subentry_reconfigure_flow(
            hass, subentry.subentry_id
        )
        options = await hass.config_entries.subentries.async_configure(
            subentry_flow["flow_id"],
            {CONF_CHAT_MODEL: "qwen3-tts-clone"},
        )
        await hass.async_block_till_done()

    assert options["type"] is FlowResultType.ABORT
    assert options["reason"] == "reconfigure_successful"
    assert subentry.data[CONF_TTS_VOICES] == ["janet", "jinx", "zara"]


async def test_tts_reconfigure_keeps_registry_when_endpoint_silent(
    hass: HomeAssistant, mock_config_entry, mock_init_component
) -> None:
    """An endpoint that does not answer must not erase a stored registry."""
    subentry = [
        s for s in mock_config_entry.subentries.values() if s.subentry_type == "tts"
    ][0]
    hass.config_entries.async_update_subentry(
        mock_config_entry,
        subentry,
        data={**RECOMMENDED_TTS_OPTIONS, CONF_TTS_VOICES: ["janet", "zara"]},
    )
    await hass.async_block_till_done()

    with patch(
        "custom_components.ha_assist_openai_compatible.config_flow.async_fetch_voices",
        new_callable=AsyncMock,
        return_value=None,
    ):
        subentry_flow = await mock_config_entry.start_subentry_reconfigure_flow(
            hass, subentry.subentry_id
        )
        options = await hass.config_entries.subentries.async_configure(
            subentry_flow["flow_id"],
            {CONF_CHAT_MODEL: "qwen3-tts-clone"},
        )
        await hass.async_block_till_done()

    assert options["type"] is FlowResultType.ABORT
    assert subentry.data[CONF_TTS_VOICES] == ["janet", "zara"]


async def test_reauth(hass: HomeAssistant) -> None:
    """Test we can reauthenticate."""
    # Pretend we already set up a config entry.
    hass.config.components.add("ha_assist_openai_compatible")
    mock_config_entry = MockConfigEntry(
        domain=DOMAIN,
        data={CONF_API_KEY: "old-key", CONF_BASE_URL: TEST_BASE_URL},
        state=config_entries.ConfigEntryState.LOADED,
    )

    mock_config_entry.add_to_hass(hass)
    result = await mock_config_entry.start_reauth_flow(hass)

    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "reauth_confirm"

    with (
        patch(
            "custom_components.ha_assist_openai_compatible.config_flow.openai.resources.models.AsyncModels.list",
            new_callable=AsyncMock,
        ),
        patch(
            "custom_components.ha_assist_openai_compatible.async_setup_entry",
            return_value=True,
        ),
    ):
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"],
            {
                CONF_API_KEY: "new_api_key",
                CONF_BASE_URL: TEST_BASE_URL,
            },
        )
        await hass.async_block_till_done()

    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "reauth_successful"
    assert mock_config_entry.data[CONF_API_KEY] == "new_api_key"


async def test_reauth_preserves_base_url(hass: HomeAssistant) -> None:
    """Reauth must not silently reset a configured base_url to the default.

    Regression test: async_step_reauth_confirm used to show
    STEP_USER_DATA_SCHEMA without prefilling suggested values (unlike
    async_step_user, which does), so the reauth form displayed
    TEST_BASE_URL instead of the entry's actual base_url -- and a user
    re-authenticating after a key rotation would have their integration
    silently repointed from their configured endpoint (e.g. LiteLLM) back to
    api.openai.com.
    """
    hass.config.components.add("ha_assist_openai_compatible")
    configured_base_url = "http://192.0.2.10:4000/v1"
    mock_config_entry = MockConfigEntry(
        domain=DOMAIN,
        data={CONF_API_KEY: "old-key", CONF_BASE_URL: configured_base_url},
        state=config_entries.ConfigEntryState.LOADED,
        version=2,
        minor_version=7,
    )
    mock_config_entry.add_to_hass(hass)

    result = await mock_config_entry.start_reauth_flow(hass)
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "reauth_confirm"

    # The shown form must suggest the entry's own base_url, not the schema
    # default -- this is the actual bug. Without the fix this assertion
    # fails because no suggested_value is set at all.
    schema_keys = result["data_schema"].schema
    base_url_marker = next(k for k in schema_keys if k == CONF_BASE_URL)
    assert base_url_marker.description == {"suggested_value": configured_base_url}

    with (
        patch(
            "custom_components.ha_assist_openai_compatible.config_flow.openai.resources.models.AsyncModels.list",
            new_callable=AsyncMock,
        ),
        patch(
            "custom_components.ha_assist_openai_compatible.async_setup_entry",
            return_value=True,
        ),
    ):
        # A real browser resubmits whatever is displayed in the form, so an
        # unmodified base_url field is submitted back as-is alongside the
        # new key -- this is what "the user didn't touch the field" means.
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"],
            {
                CONF_API_KEY: "new_api_key",
                CONF_BASE_URL: configured_base_url,
            },
        )
        await hass.async_block_till_done()

    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "reauth_successful"
    assert mock_config_entry.data[CONF_API_KEY] == "new_api_key"
    assert mock_config_entry.data[CONF_BASE_URL] == configured_base_url


@pytest.mark.parametrize(
    ("current_llm_apis", "suggested_llm_apis", "expected_options"),
    [
        # HA 2026.12 registers the built-in agent's `homeassistant` control
        # API alongside the assist pipeline; the flow lists what the
        # registry actually offers. Minimum HA version is 2026.12 (hacs.json).
        ("assist", ["assist"], ["assist", "homeassistant"]),
        (["assist"], ["assist"], ["assist", "homeassistant"]),
        ("non-existent", [], ["assist", "homeassistant"]),
        (["non-existent"], [], ["assist", "homeassistant"]),
        (["assist", "non-existent"], ["assist"], ["assist", "homeassistant"]),
    ],
)
async def test_reconfigure_conversation_subentry_llm_api_schema(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component,
    current_llm_apis: list[str],
    suggested_llm_apis: list[str],
    expected_options: list[str],
) -> None:
    """Test llm_hass_api field values when reconfiguring a conversation subentry."""
    subentry = next(iter(mock_config_entry.subentries.values()))
    hass.config_entries.async_update_subentry(
        mock_config_entry,
        subentry,
        data={**subentry.data, CONF_LLM_HASS_API: current_llm_apis},
    )
    await hass.async_block_till_done()

    with patch(
        "custom_components.ha_assist_openai_compatible.config_flow.openai.AsyncOpenAI.models",
    ):
        subentry_flow = await mock_config_entry.start_subentry_reconfigure_flow(
            hass, subentry.subentry_id
        )

    assert subentry_flow["type"] is FlowResultType.FORM

    # The API surface now lives on the Tools screen (it is the tool list).
    # Walk there on defaults; every box renders, collapsed or not.
    while (
        subentry_flow["type"] is FlowResultType.FORM
        and subentry_flow["step_id"] != "tools_settings"
    ):
        subentry_flow = await hass.config_entries.subentries.async_configure(
            subentry_flow["flow_id"], {}
        )
        await hass.async_block_till_done()
    assert subentry_flow["type"] is FlowResultType.FORM

    # Only valid LLM APIs should be suggested and shown as options. The field
    # lives at the top of the tools step — look through any grouping anyway.
    schema = subentry_flow["data_schema"].schema
    key = field_marker(schema, CONF_LLM_HASS_API)
    assert key is not None
    assert key.description
    assert key.description.get("suggested_value") == suggested_llm_apis
    field_schema = schema[key] if key in schema else None
    if field_schema is None:
        # The marker lives nested inside a section; find its value there.
        from homeassistant.data_entry_flow import section as flow_section

        for value in schema.values():
            if isinstance(value, flow_section) and key in value.schema.schema:
                field_schema = value.schema.schema[key]
                break
    assert field_schema is not None
    assert field_schema.config
    assert [
        opt["value"] for opt in field_schema.config.get("options")
    ] == expected_options


async def _reconfigure_cap(
    hass: HomeAssistant, mock_config_entry, subentry, cap: float | None
) -> None:
    """Drive the reconfigure wizard through the tools step with a cap."""
    flow = await mock_config_entry.start_subentry_reconfigure_flow(
        hass, subentry.subentry_id
    )
    for expected_step in ("turn_settings", "tools_settings"):
        flow = await hass.config_entries.subentries.async_configure(
            flow["flow_id"], {}
        )
        assert flow["type"] is FlowResultType.FORM
        assert flow["step_id"] == expected_step
    flow = await hass.config_entries.subentries.async_configure(
        flow["flow_id"],
        {} if cap is None else {CONF_MAX_TOOL_CALLS: cap},
    )
    assert flow["type"] is FlowResultType.FORM
    assert flow["step_id"] == "reasoning_settings"
    flow = await hass.config_entries.subentries.async_configure(
        flow["flow_id"],
        {CONF_REASONING_EFFORT: "low"},
    )
    assert flow["type"] is FlowResultType.ABORT
    assert flow["reason"] == "reconfigure_successful"
    await hass.async_block_till_done()


async def test_subentry_reconfigure_tool_call_cap(
    hass: HomeAssistant, mock_config_entry, mock_init_component
) -> None:
    """The tool-call cap updates on reconfigure in both directions."""
    subentry = next(iter(mock_config_entry.subentries.values()))
    hass.config_entries.async_update_subentry(
        mock_config_entry, subentry, data={**subentry.data, CONF_MAX_TOOL_CALLS: 5}
    )
    await hass.async_block_till_done()

    # Back to the default: the stored deviation must be removed, not kept.
    await _reconfigure_cap(hass, mock_config_entry, subentry, 10.0)
    assert CONF_MAX_TOOL_CALLS not in subentry.data

    # A deviation is stored as an int even though the selector sends floats.
    await _reconfigure_cap(hass, mock_config_entry, subentry, 3.0)
    assert subentry.data[CONF_MAX_TOOL_CALLS] == 3
    assert isinstance(subentry.data[CONF_MAX_TOOL_CALLS], int)



async def _reconfigure_dialect(
    hass: HomeAssistant, mock_config_entry, subentry, dialect: str
) -> None:
    """Drive the non-recommended conversation flow, submitting a dialect."""
    # No models patch here: mock_init_component keeps GET /models mocked for
    # the whole test, which is what the post-save entry reload runs against.
    flow = await mock_config_entry.start_subentry_reconfigure_flow(
        hass, subentry.subentry_id
    )
    flow = await hass.config_entries.subentries.async_configure(
        flow["flow_id"],
        {CONF_API_DIALECT: dialect},
    )
    assert flow["type"] is FlowResultType.FORM
    assert flow["step_id"] == "turn_settings"
    flow = await hass.config_entries.subentries.async_configure(
        flow["flow_id"], {}
    )
    assert flow["type"] is FlowResultType.FORM
    assert flow["step_id"] == "tools_settings"
    flow = await hass.config_entries.subentries.async_configure(
        flow["flow_id"], {}
    )
    assert flow["type"] is FlowResultType.FORM
    assert flow["step_id"] == "reasoning_settings"
    flow = await hass.config_entries.subentries.async_configure(
        flow["flow_id"], {CONF_REASONING_EFFORT: "low"}
    )
    assert flow["type"] is FlowResultType.ABORT
    assert flow["reason"] == "reconfigure_successful"
    await hass.async_block_till_done()


async def test_subentry_reconfigure_dialect_back_to_default(
    hass: HomeAssistant, mock_config_entry, mock_init_component
) -> None:
    """The wire dialect updates in both directions.

    Back to the Responses default stores nothing — but a stored
    'chat' must actually be REMOVED: the flow saves merged options, so
    popping only from user_input lets the old dialect survive the save.
    """
    subentry = next(iter(mock_config_entry.subentries.values()))
    hass.config_entries.async_update_subentry(
        mock_config_entry,
        subentry,
        data={**subentry.data, CONF_API_DIALECT: DIALECT_CHAT},
    )
    await hass.async_block_till_done()

    await _reconfigure_dialect(hass, mock_config_entry, subentry, DIALECT_RESPONSES)
    assert CONF_API_DIALECT not in subentry.data

    # Forward direction still stores the deliberate deviation.
    await _reconfigure_dialect(hass, mock_config_entry, subentry, DIALECT_CHAT)
    assert subentry.data[CONF_API_DIALECT] == DIALECT_CHAT


async def test_tts_reconfigure_clears_request_parameters(
    hass: HomeAssistant, mock_config_entry, mock_init_component
) -> None:
    """Clearing the request-parameters field removes the stored mapping.

    HA submits an empty optional field as absent, and the flow saves merged
    options — so the stored value must be dropped from options too, or a
    cleared field silently re-persists itself.
    """
    subentry = [
        s for s in mock_config_entry.subentries.values() if s.subentry_type == "tts"
    ][0]
    hass.config_entries.async_update_subentry(
        mock_config_entry,
        subentry,
        data={**RECOMMENDED_TTS_OPTIONS, CONF_REQUEST_PARAMETERS: {"speaker": "jinx"}},
    )
    await hass.async_block_till_done()

    with patch(
        "custom_components.ha_assist_openai_compatible.config_flow.async_fetch_voices",
        new_callable=AsyncMock,
        return_value=None,
    ):
        flow = await mock_config_entry.start_subentry_reconfigure_flow(
            hass, subentry.subentry_id
        )
        result = await hass.config_entries.subentries.async_configure(
            flow["flow_id"], {CONF_CHAT_MODEL: "qwen3-tts-clone"}
        )
        await hass.async_block_till_done()

    assert result["type"] is FlowResultType.ABORT
    assert CONF_REQUEST_PARAMETERS not in subentry.data


async def test_stt_reconfigure_clears_prompt(
    hass: HomeAssistant, mock_config_entry, mock_init_component
) -> None:
    """Clearing the STT instructions really removes them.

    HA submits an empty optional field as absent and the flow saves merged
    options — without the explicit removal a cleared prompt re-persists
    itself (same class as the other cleared-field fixes, 2026-12-23).
    """
    subentry = [
        s for s in mock_config_entry.subentries.values() if s.subentry_type == "stt"
    ][0]
    hass.config_entries.async_update_subentry(
        mock_config_entry,
        subentry,
        data={**RECOMMENDED_STT_OPTIONS, CONF_PROMPT: "Remember the pirate ships."},
    )
    await hass.async_block_till_done()
    assert subentry.data[CONF_PROMPT] == "Remember the pirate ships."

    flow = await mock_config_entry.start_subentry_reconfigure_flow(
        hass, subentry.subentry_id
    )
    result = await hass.config_entries.subentries.async_configure(
        flow["flow_id"], {CONF_CHAT_MODEL: "whisper-1"}
    )
    await hass.async_block_till_done()

    assert result["type"] is FlowResultType.ABORT
    assert CONF_PROMPT not in subentry.data

    # A cleared prompt must also render EMPTY: prefilling the built-in
    # default made the clear look like it had never happened (2026-12-23).
    flow = await mock_config_entry.start_subentry_reconfigure_flow(
        hass, subentry.subentry_id
    )
    prompt_marker = next(
        m
        for m in flow["data_schema"].schema
        if str(getattr(m, "schema", m)) == CONF_PROMPT
    )
    assert (prompt_marker.description or {}).get("suggested_value") == ""


async def test_stt_reconfigure_flattens_advanced_section(
    hass: HomeAssistant, mock_config_entry, mock_init_component
) -> None:
    """Headers and request parameters arrive nested under the section key
    and are stored as flat options — the section exists only on screen.
    """
    subentry = [
        s for s in mock_config_entry.subentries.values() if s.subentry_type == "stt"
    ][0]
    flow = await mock_config_entry.start_subentry_reconfigure_flow(
        hass, subentry.subentry_id
    )
    result = await hass.config_entries.subentries.async_configure(
        flow["flow_id"],
        {
            CONF_CHAT_MODEL: "whisper-1",
            "advanced": {CONF_REQUEST_PARAMETERS: "text_mode: annotated"},
        },
    )
    await hass.async_block_till_done()

    assert result["type"] is FlowResultType.ABORT
    assert subentry.data[CONF_REQUEST_PARAMETERS] == "text_mode: annotated"
    assert "advanced" not in subentry.data


async def test_conversation_reconfigure_clears_prompt(
    hass: HomeAssistant, mock_config_entry, mock_init_component
) -> None:
    """Clearing the persona instructions removes the stored prompt.

    Same submit shape as _reconfigure_dialect, but the prompt key is absent
    the way HA submits a cleared field.
    """
    subentry = next(iter(mock_config_entry.subentries.values()))
    hass.config_entries.async_update_subentry(
        mock_config_entry,
        subentry,
        data={**subentry.data, CONF_PROMPT: "You talk like a pirate."},
    )
    await hass.async_block_till_done()
    assert subentry.data[CONF_PROMPT] == "You talk like a pirate."

    flow = await mock_config_entry.start_subentry_reconfigure_flow(
        hass, subentry.subentry_id
    )
    # The persona box renders with the stored prompt as its suggestion;
    # omitting the key is exactly how HA submits a cleared field.
    flow = await hass.config_entries.subentries.async_configure(flow["flow_id"], {})
    assert flow["type"] is FlowResultType.FORM
    assert flow["step_id"] == "turn_settings"
    flow = await hass.config_entries.subentries.async_configure(flow["flow_id"], {})
    assert flow["type"] is FlowResultType.FORM
    assert flow["step_id"] == "tools_settings"
    flow = await hass.config_entries.subentries.async_configure(flow["flow_id"], {})
    assert flow["type"] is FlowResultType.FORM
    assert flow["step_id"] == "reasoning_settings"
    flow = await hass.config_entries.subentries.async_configure(
        flow["flow_id"], {CONF_REASONING_EFFORT: "low"}
    )
    assert flow["type"] is FlowResultType.ABORT
    await hass.async_block_till_done()
    assert CONF_PROMPT not in subentry.data
