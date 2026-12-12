"""Reconfigure validates with the STORED api_key when the field is left blank.

The reconfigure field says a blank key "keeps what's already there" —
validation previously ran against the placeholder, which reported
invalid_auth against any server that actually requires authentication, so
changing base_url forced re-typing a key the user never edited.
"""

from unittest.mock import AsyncMock, patch

from homeassistant import config_entries
from homeassistant.const import CONF_API_KEY
from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import FlowResultType

from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.local_openai_compatible.const import (
    CONF_BASE_URL,
    DOMAIN,
)


async def _start_reconfigure(hass: HomeAssistant, entry: MockConfigEntry):
    flow = await hass.config_entries.flow.async_init(
        DOMAIN,
        context={
            "source": config_entries.SOURCE_RECONFIGURE,
            "entry_id": entry.entry_id,
        },
    )
    assert flow["type"] is FlowResultType.FORM
    assert flow["step_id"] == "reconfigure"
    return flow


async def test_blank_key_validates_with_stored_key(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component,
) -> None:
    """A blank key submit validates the connection with the stored key."""
    flow = await _start_reconfigure(hass, mock_config_entry)
    stored_key = mock_config_entry.data[CONF_API_KEY]

    with patch(
        "custom_components.local_openai_compatible.config_flow.validate_input",
        new_callable=AsyncMock,
    ) as validate:
        flow = await hass.config_entries.flow.async_configure(
            flow["flow_id"],
            {
                # Same URL with a trailing slash: normalization must strip it
                # before both validation and comparison, so no reload happens.
                CONF_BASE_URL: mock_config_entry.data[CONF_BASE_URL] + "/",
                CONF_API_KEY: "",
            },
        )
        await hass.async_block_till_done()

    assert flow["reason"] == "reconfigure_successful"
    # Validation saw the stored key, not the placeholder, and the normalized URL.
    seen = validate.call_args.args[1]
    assert seen[CONF_API_KEY] == stored_key
    assert seen[CONF_BASE_URL] == mock_config_entry.data[CONF_BASE_URL]
    # The stored key is untouched.
    assert mock_config_entry.data[CONF_API_KEY] == stored_key


async def test_typed_key_validates_with_typed_key(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component,
) -> None:
    """An explicitly typed key overrides the stored one for validation."""
    flow = await _start_reconfigure(hass, mock_config_entry)

    with patch(
        "custom_components.local_openai_compatible.config_flow.validate_input",
        new_callable=AsyncMock,
    ) as validate:
        flow = await hass.config_entries.flow.async_configure(
            flow["flow_id"],
            {
                CONF_BASE_URL: mock_config_entry.data[CONF_BASE_URL],
                CONF_API_KEY: "typed-key",
            },
        )
        await hass.async_block_till_done()

    assert flow["reason"] == "reconfigure_successful"
    assert validate.call_args.args[1][CONF_API_KEY] == "typed-key"
    assert mock_config_entry.data[CONF_API_KEY] == "typed-key"
