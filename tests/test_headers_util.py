"""Merge semantics for custom HTTP headers, shared by every endpoint entity.

The behavior contract: provider first, profile overrides by name (HTTP names
are case-insensitive, provider spelling kept), empty profile value drops the
inherited header, values render as Jinja with conversation_id in scope, a
template error sends an empty value for that header rather than failing the
request.
"""

from homeassistant.core import HomeAssistant

from custom_components.ha_assist_openai_compatible.headers_util import (
    render_merged_headers,
)


async def test_provider_headers_alone(hass: HomeAssistant) -> None:
    assert render_merged_headers(hass, ["x-tenant=acme"], None) == {
        "x-tenant": "acme"
    }


async def test_profile_overrides_case_insensitively_keeps_spelling(
    hass: HomeAssistant,
) -> None:
    merged = render_merged_headers(
        hass, ["x-tenant=acme", "x-keep=on"], "X-Tenant: nova"
    )
    assert merged == {"x-tenant": "nova", "x-keep": "on"}


async def test_empty_profile_value_drops_inherited(hass: HomeAssistant) -> None:
    merged = render_merged_headers(
        hass, ["x-tenant=acme", "x-keep=on"], "x-tenant:"
    )
    assert merged == {"x-keep": "on"}


async def test_empty_without_inherited_is_not_added(hass: HomeAssistant) -> None:
    merged = render_merged_headers(hass, None, "x-nothing:")
    assert merged == {}


async def test_profile_only_header_added(hass: HomeAssistant) -> None:
    assert render_merged_headers(hass, None, "x-profile: solo") == {
        "x-profile": "solo"
    }


async def test_nothing_configured_returns_empty(hass: HomeAssistant) -> None:
    assert render_merged_headers(hass, None, None) == {}


async def test_template_renders_with_conversation_id(
    hass: HomeAssistant,
) -> None:
    merged = render_merged_headers(
        hass,
        'x-conv: "{{ conversation_id }}"',
        None,
        conversation_id="sess-1",
    )
    assert merged == {"x-conv": "sess-1"}


async def test_template_error_yields_empty_value(hass: HomeAssistant) -> None:
    # Stored as a mapping: unquoted `{{` would fail YAML parsing before the
    # renderer ever sees it — the config flow rejects that at submit time.
    merged = render_merged_headers(hass, {"x-bad": "{{ 1 +"}, None)
    assert merged == {"x-bad": ""}


async def test_yaml_scalars_become_text(hass: HomeAssistant) -> None:
    merged = render_merged_headers(hass, None, "x-n: 5\nx-b: true")
    assert merged == {"x-n": "5", "x-b": "True"}
