"""The settings screens must survive serialization and localization.

The config UI is built from these schemas in the browser: a step schema that
will not serialize, or a description string with an unbound brace token,
breaks the whole form ("Translation error") instead of showing settings.
Sections are part of the contract now, so this walks the wizard, checks the
expandable boxes serialize with their nested fields intact, and that every
shipped string is safe for the frontend's IntlMessageFormat localization.
"""

from __future__ import annotations

import json
import re
from typing import Any

from homeassistant.config_entries import SOURCE_USER
from homeassistant.const import CONF_NAME
from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import FlowResultType
from homeassistant.helpers import config_validation as cv
import probatio

from custom_components.ha_assist_openai_compatible.const import (
    CONF_CHAT_MODEL,
    CONF_PROMPT,
    CONF_RECOMMENDED,
)

# Tokens the flows supply via description_placeholders are discovered from
# config_flow.py below; HA's exception machinery always supplies these.
EXTRA_ALLOWED_TOKENS = {"config_entry"}

# The groups each settings step must render as collapsible boxes.
EXPECTED_SECTIONS = {
    ("conversation", "init"): {"persona", "headers"},
    ("conversation", "additional"): {
        "generation",
        "context_injection",
        "voice",
        "identity_history",
    },
    ("conversation", "tools"): {"web_search", "web_fetch"},
    ("ai_task_data", "init"): {"headers"},
    ("ai_task_data", "additional"): {"generation"},
    ("tts", "init"): {"advanced"},
}


def _flow_supplied_tokens() -> set[str]:
    """Placeholder keys the flow actually passes to async_show_form."""
    src = open("custom_components/ha_assist_openai_compatible/config_flow.py").read()
    keys: set[str] = set()
    for match in re.finditer(
        r"description_placeholders=\{(?:[^{}]|\{[^{}]*\})*\}", src, re.DOTALL
    ):
        body = match.group(0)
        keys.update(re.findall(r'"([A-Za-z_][A-Za-z0-9_]*)"\s*:', body))
    return keys | EXTRA_ALLOWED_TOKENS


def _iter_strings(node: Any, path: str = ""):
    if isinstance(node, dict):
        for key, value in node.items():
            yield from _iter_strings(value, f"{path}.{key}")
    elif isinstance(node, str):
        yield path, node


def test_no_unbound_brace_tokens() -> None:
    """Every shipped string is safe for IntlMessageFormat.

    Literal brace tokens throw in the frontend unless the flow supplies them
    via description_placeholders; only tokens the flow really provides may
    appear at all.
    """
    allowed = _flow_supplied_tokens()
    strings = json.load(
        open("custom_components/ha_assist_openai_compatible/strings.json")
    )
    offenders = [
        (path, text)
        for path, text in _iter_strings(strings)
        if not text.startswith("[%key:")
        and any(token not in allowed for token in re.findall(r"\{([^{}]+)\}", text))
    ]
    assert not offenders, f"unbound brace tokens in strings: {offenders}"


def test_en_json_ships_section_names() -> None:
    """The generated catalog carries the section titles the UI renders."""
    en = json.load(
        open("custom_components/ha_assist_openai_compatible/translations/en.json")
    )
    for (subentry_type, step_id), sections in EXPECTED_SECTIONS.items():
        shipped = en["config_subentries"][subentry_type]["step"][step_id]
        assert "sections" in shipped, f"{subentry_type}.{step_id}: no sections shipped"
        for name in sections:
            assert shipped["sections"][name].get("name"), (
                f"{subentry_type}.{step_id}.{name}: no title"
            )


def _defaults_from_schema(data_schema: Any) -> dict[str, Any]:
    """A submission filling every field the form gives a real default to."""
    from homeassistant.data_entry_flow import section as flow_section

    payload: dict[str, Any] = {}
    for key, value in data_schema.schema.items():
        if isinstance(value, flow_section):
            continue  # UI-only grouping, never carries a default
        name = str(getattr(key, "schema", key))
        default = getattr(key, "default", None)
        if type(default).__name__ == "Undefined" or default is None:
            continue
        if callable(default):
            try:
                default = default({})
            except Exception:  # noqa: BLE001 — needs real flow options
                continue
        payload[name] = default
    return payload


async def _collect_forms(
    hass: HomeAssistant,
    mock_config_entry,
    subentry_type: str,
    first_payload: dict[str, Any],
) -> list[dict]:
    """Walk the creation wizard, collecting every form it shows."""
    result = await hass.config_entries.subentries.async_init(
        (mock_config_entry.entry_id, subentry_type), context={"source": SOURCE_USER}
    )
    forms: list[dict] = []
    seen: set[str] = set()
    guard = 0
    while result.get("type") is FlowResultType.FORM and guard < 8:
        guard += 1
        forms.append(result)
        step_id = result["step_id"]
        if step_id == "init":
            payload = dict(first_payload)
        elif step_id in seen:
            break  # the flow rejected our defaults; we have the form anyway
        else:
            payload = _defaults_from_schema(result["data_schema"])
        seen.add(step_id)
        result = await hass.config_entries.subentries.async_configure(
            result["flow_id"], payload
        )
        await hass.async_block_till_done()
    return forms


async def test_every_step_serializes_with_its_sections(
    hass: HomeAssistant,
    mock_init_component: None,
    mock_config_entry,
) -> None:
    """All wizard forms serialize to UI field lists, sections intact."""
    first_payloads = {
        "conversation": {
            CONF_NAME: "ui-test",
            CONF_CHAT_MODEL: "",
            CONF_PROMPT: "You are a test agent.",
            CONF_RECOMMENDED: False,
        },
        "ai_task_data": {
            CONF_NAME: "ui-task",
            CONF_CHAT_MODEL: "",
            CONF_RECOMMENDED: False,
        },
    }
    for subentry_type, payload in first_payloads.items():
        for form in await _collect_forms(
            hass, mock_config_entry, subentry_type, payload
        ):
            step_id = form["step_id"]
            fields = probatio.to_field_list(
                form["data_schema"].schema, custom_serializer=cv.custom_serializer
            )
            boxes = {
                field["name"]: field
                for field in fields
                if field.get("type") == "expandable"
            }
            expected = EXPECTED_SECTIONS.get((subentry_type, step_id), set())
            assert set(boxes) == expected, (
                f"{subentry_type}.{step_id}: sections {sorted(boxes)} "
                f"!= expected {sorted(expected)}"
            )
            for name, box in boxes.items():
                assert box.get("schema"), f"{step_id}.{name}: empty box renders nothing"
