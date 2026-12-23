"""Each endpoint type picks its model from what the provider advertises.

Defaulting a model field to a catalog name offers no way to see
what the endpoint actually serves, so configuring a proxy meant typing exact
model ids from memory -- and for conversation/AI Task the field was skipped
entirely unless you knew to untick "recommended" first.
"""

from unittest.mock import patch

import pytest

from homeassistant import config_entries
from homeassistant.const import CONF_NAME
from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import FlowResultType
from homeassistant.helpers.selector import SelectSelector

from pytest_homeassistant.common import MockConfigEntry

from custom_components.ha_assist_openai_compatible.const import (
    CONF_CHAT_MODEL,
)

PROVIDER_MODELS = ["claude-sonnet-4-6", "gpt-4o-mini", "whisper-1"]
DISCOVERY = "custom_components.ha_assist_openai_compatible.config_flow.async_fetch_model_ids"
# The TTS flow filters for audio-capable models; capability filtering itself
# is tested in test_model_list.py, so here both discovery names return the
# same provider list.
AUDIO_DISCOVERY = (
    "custom_components.ha_assist_openai_compatible.config_flow.async_fetch_audio_model_ids"
)
TRANSCRIPTION_DISCOVERY = (
    "custom_components.ha_assist_openai_compatible.config_flow.async_fetch_transcription_model_ids"
)


def _field(result: dict, key: str):
    """Return the schema field for key in a shown form."""
    schema = result["data_schema"].schema
    return next(value for marker, value in schema.items() if marker == key)


async def _model_step(
    hass: HomeAssistant,
    entry: MockConfigEntry,
    subentry_type: str,
    models: list[str],
) -> dict:
    """Return the form that asks for the model, for any endpoint type.

    All four types ask on the first screen, so that picking a model never
    depends on noticing the "recommended" checkbox first.
    """
    with (
        patch(DISCOVERY, return_value=models),
        patch(AUDIO_DISCOVERY, return_value=models),
        patch(TRANSCRIPTION_DISCOVERY, return_value=models),
    ):
        result = await hass.config_entries.subentries.async_init(
            (entry.entry_id, subentry_type),
            context={"source": config_entries.SOURCE_USER},
        )
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "init"
    return result


@pytest.mark.parametrize(
    "subentry_type", ["conversation", "ai_task_data", "stt", "tts"]
)
async def test_every_type_offers_the_providers_models(
    hass: HomeAssistant,
    mock_init_component: None,
    mock_config_entry: MockConfigEntry,
    subentry_type: str,
) -> None:
    """All four endpoint types get a dropdown, not a free-text box."""
    result = await _model_step(
        hass, mock_config_entry, subentry_type, PROVIDER_MODELS
    )

    field = _field(result, CONF_CHAT_MODEL)
    assert isinstance(field, SelectSelector)
    assert field.config["options"] == PROVIDER_MODELS
    # A provider may route a model it does not advertise.
    assert field.config["custom_value"] is True


@pytest.mark.parametrize(
    "subentry_type", ["conversation", "ai_task_data", "stt", "tts"]
)
async def test_falls_back_to_free_text_when_provider_lists_nothing(
    hass: HomeAssistant,
    mock_init_component: None,
    mock_config_entry: MockConfigEntry,
    subentry_type: str,
) -> None:
    """An endpoint without /v1/models must still be configurable by hand."""
    result = await _model_step(hass, mock_config_entry, subentry_type, [])

    assert _field(result, CONF_CHAT_MODEL) is str


async def test_the_wizard_never_shortcuts_past_the_model(
    hass: HomeAssistant,
    mock_init_component: None,
    mock_config_entry: MockConfigEntry,
) -> None:
    """The first screen asks for the model and the wizard keeps walking:
    nothing creates a subentry before every screen was shown."""
    with patch(DISCOVERY, return_value=PROVIDER_MODELS):
        result = await hass.config_entries.subentries.async_init(
            (mock_config_entry.entry_id, "conversation"),
            context={"source": config_entries.SOURCE_USER},
        )
        assert result["type"] is FlowResultType.FORM
        assert CONF_CHAT_MODEL in [str(k) for k in result["data_schema"].schema]
        result = await hass.config_entries.subentries.async_configure(
            result["flow_id"],
            {CONF_NAME: "Gyro via LiteLLM", CONF_CHAT_MODEL: "gyro-m"},
        )

    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "turn_settings"


async def test_a_non_openai_model_name_survives_the_flow(
    hass: HomeAssistant,
    mock_init_component: None,
    mock_config_entry: MockConfigEntry,
) -> None:
    """The point: the stored model is the provider's, and none of
    a name-prefix gate would reject it."""
    with patch(DISCOVERY, return_value=PROVIDER_MODELS):
        result = await hass.config_entries.subentries.async_init(
            (mock_config_entry.entry_id, "conversation"),
            context={"source": config_entries.SOURCE_USER},
        )
        # The model is chosen on the very first screen, alongside the name.
        result = await hass.config_entries.subentries.async_configure(
            result["flow_id"],
            {
                CONF_NAME: "Sonnet via LiteLLM",
                CONF_CHAT_MODEL: "claude-sonnet-4-6",
            },
        )
        await hass.async_block_till_done()
        # Walk the remaining screens on their defaults.
        while result["type"] is FlowResultType.FORM:
            result = await hass.config_entries.subentries.async_configure(
                result["flow_id"], {}
            )
            await hass.async_block_till_done()

    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert result["title"] == "Sonnet via LiteLLM"
    assert result["data"][CONF_CHAT_MODEL] == "claude-sonnet-4-6"
