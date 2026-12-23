"""A failed config-flow submit must re-render with what was typed.

Regression tests for values vanishing when a form comes back after an
error: the main entry's reconfigure re-suggested the stored connection
data (a rejected key/URL reappeared as the old one), and the decision-model
init step re-suggested a stale name when a model was missing. The generic
OpenAI-shape flow has no model-allow-list anymore, so the only init-step
rejection left is a decision flow submitted without a model.
"""

from unittest.mock import AsyncMock, patch

import httpx
from openai import AuthenticationError

from homeassistant import config_entries
from homeassistant.const import CONF_API_KEY, CONF_NAME
from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import FlowResultType
from homeassistant.data_entry_flow import section as flow_section

from pytest_homeassistant.common import MockConfigEntry

from custom_components.ha_assist_openai_compatible.const import (
    CONF_BASE_URL,
    CONF_CHAT_MODEL,
    CONF_CUSTOM_HEADERS,
    DOMAIN,
)


def _schema_markers(schema):
    """Yield every field marker in the shown form, section contents included."""
    yield from schema
    for value in schema.values():
        if isinstance(value, flow_section):
            yield from value.schema.schema


def _suggested(result: dict, key: str):
    """Return the suggested_value rendered for `key` in the shown form."""
    marker = next(m for m in _schema_markers(result["data_schema"].schema) if m == key)
    return (marker.description or {}).get("suggested_value")


async def test_main_reconfigure_error_keeps_typed_values(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component,
) -> None:
    """After a failed validation the reconfigure form re-shows the typed values."""
    flow = await hass.config_entries.flow.async_init(
        DOMAIN,
        context={
            "source": config_entries.SOURCE_RECONFIGURE,
            "entry_id": mock_config_entry.entry_id,
        },
    )
    assert flow["type"] is FlowResultType.FORM
    assert flow["step_id"] == "reconfigure"

    typed_url = "http://192.0.2.99:8000/v1"
    with patch(
        "custom_components.ha_assist_openai_compatible.config_flow.openai.resources.models.AsyncModels.list",
        new_callable=AsyncMock,
        side_effect=AuthenticationError(
            response=httpx.Response(401, request=httpx.Request("GET", "https://example.test/v1/models")),
            body=None,
            message=None,
        ),
    ):
        flow = await hass.config_entries.flow.async_configure(
            flow["flow_id"],
            {
                CONF_BASE_URL: typed_url,
                CONF_API_KEY: "typed-key",
                CONF_CUSTOM_HEADERS: "x-a: 1\nx-b: 2",
            },
        )

    assert flow["type"] is FlowResultType.FORM
    assert flow["errors"] == {"base": "invalid_auth"}
    # The typed values, not the entry's stored ones (base_url differs; the
    # YAML text round-trips verbatim).
    assert _suggested(flow, CONF_BASE_URL) == typed_url
    assert _suggested(flow, CONF_API_KEY) == "typed-key"
    assert _suggested(flow, CONF_CUSTOM_HEADERS) == "x-a: 1\nx-b: 2"


async def test_main_reconfigure_cleared_headers_survive_error(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component,
) -> None:
    """A cleared headers field must stay cleared when validation fails.

    HA strips empty text fields from the submit, so omission is the only
    way the UI can express "I deleted these". Re-suggesting the stored
    headers on the error re-render reads as the deletion being ignored.
    """
    hass.config_entries.async_update_entry(
        mock_config_entry,
        data={**mock_config_entry.data, CONF_CUSTOM_HEADERS: "x-a: b"},
    )
    flow = await hass.config_entries.flow.async_init(
        DOMAIN,
        context={
            "source": config_entries.SOURCE_RECONFIGURE,
            "entry_id": mock_config_entry.entry_id,
        },
    )
    # First render prefills from the stored headers.
    assert _suggested(flow, CONF_CUSTOM_HEADERS) == "x-a: b"

    with patch(
        "custom_components.ha_assist_openai_compatible.config_flow.openai.resources.models.AsyncModels.list",
        new_callable=AsyncMock,
        side_effect=AuthenticationError(
            response=httpx.Response(401, request=httpx.Request("GET", "https://example.test/v1/models")),
            body=None,
            message=None,
        ),
    ):
        flow = await hass.config_entries.flow.async_configure(
            flow["flow_id"],
            {CONF_BASE_URL: mock_config_entry.data[CONF_BASE_URL]},
        )

    assert flow["type"] is FlowResultType.FORM
    assert flow["errors"] == {"base": "invalid_auth"}
    assert _suggested(flow, CONF_CUSTOM_HEADERS) == ""


async def test_main_reconfigure_removes_cleared_headers(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component,
) -> None:
    """Submitting without the headers field clears them from the entry."""
    hass.config_entries.async_update_entry(
        mock_config_entry,
        data={**mock_config_entry.data, CONF_CUSTOM_HEADERS: "x-a: b"},
    )
    flow = await hass.config_entries.flow.async_init(
        DOMAIN,
        context={
            "source": config_entries.SOURCE_RECONFIGURE,
            "entry_id": mock_config_entry.entry_id,
        },
    )

    with patch(
        "custom_components.ha_assist_openai_compatible.config_flow.openai.resources.models.AsyncModels.list",
        new_callable=AsyncMock,
    ):
        flow = await hass.config_entries.flow.async_configure(
            flow["flow_id"],
            {CONF_BASE_URL: mock_config_entry.data[CONF_BASE_URL]},
        )
        await hass.async_block_till_done()

    assert flow["type"] is FlowResultType.ABORT
    # The flow aborts with "updated_no_reload"; HA's reconfigure machinery
    # presents that to the UI as reconfigure_successful.
    assert flow["reason"] == "reconfigure_successful"
    assert mock_config_entry.data.get(CONF_CUSTOM_HEADERS) == ""


async def test_stt_reconfigure_removes_cleared_headers(
    hass: HomeAssistant, mock_config_entry, mock_init_component
) -> None:
    """A profile's cleared headers must not re-persist through their default.

    HA strips cleared optional fields from the submit, so the headers field
    must carry an empty schema default — a stored-value default re-injects
    what the user just deleted, and the field can never be cleared. The
    main-entry flow already behaves this way; profile fields must match.
    """
    subentry = [
        s for s in mock_config_entry.subentries.values() if s.subentry_type == "stt"
    ][0]
    hass.config_entries.async_update_subentry(
        mock_config_entry,
        subentry,
        data={**subentry.data, CONF_CUSTOM_HEADERS: "x-a: b"},
    )
    await hass.async_block_till_done()

    flow = await mock_config_entry.start_subentry_reconfigure_flow(
        hass, subentry.subentry_id
    )
    # The stored headers still prefill the first render.
    assert _suggested(flow, CONF_CUSTOM_HEADERS) == "x-a: b"

    # HA submits a cleared field as absent — the stored value must not survive.
    result = await hass.config_entries.subentries.async_configure(
        flow["flow_id"], {CONF_CHAT_MODEL: "gpt-4o-mini-transcribe-2025-12-15"}
    )
    await hass.async_block_till_done()

    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "reconfigure_successful"
    assert CONF_CUSTOM_HEADERS not in subentry.data


async def test_evaluate_subentry_init_error_keeps_typed_name(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component,
) -> None:
    """A decision-model flow without a model must keep the entered name."""
    flow = await hass.config_entries.subentries.async_init(
        (mock_config_entry.entry_id, "ai_task_evaluate"),
        context={"source": config_entries.SOURCE_USER},
    )
    assert flow["type"] is FlowResultType.FORM
    assert flow["step_id"] == "init"

    flow = await hass.config_entries.subentries.async_configure(
        flow["flow_id"],
        {CONF_NAME: "Decider"},
    )

    assert flow["type"] is FlowResultType.FORM
    assert flow["errors"] == {"chat_model": "empty_model"}
    assert _suggested(flow, CONF_NAME) == "Decider"
