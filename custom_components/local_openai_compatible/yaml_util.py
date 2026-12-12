"""YAML parsing for the free-form config fields (headers, request parameters).

The config flow collects these fields as multiline text; this module is the
single place that turns that text into structured values, so the flow and the
runtime agree on one grammar. The flow validates through parse_mapping() to
fail a typo with a form error instead of an opaque request failure later;
entities parse the stored text per request.

The stored text is exactly what the user typed (comments survive), which also
makes it a readable record of what a provider is configured to send.
"""

from __future__ import annotations

from typing import Any

import yaml


class YAMLError(ValueError):
    """Raised when field text is not a usable YAML mapping."""


def parse_mapping(text: Any) -> dict[str, Any]:
    """Parse stored field content into a mapping.

    Accepts the YAML text the field now stores, a dict (tests), and the
    legacy list of "key=value" pair strings written by older builds, so any
    shape on disk parses the same way. Blank input is an empty mapping.
    """
    if text is None:
        return {}
    if isinstance(text, dict):
        return {str(key): value for key, value in text.items()}
    if isinstance(text, list):
        pairs: dict[str, Any] = {}
        for item in text:
            if not isinstance(item, str) or "=" not in item:
                continue
            key, _, value = item.partition("=")
            key = key.strip()
            if key:
                pairs[key] = value
        return pairs
    if not str(text).strip():
        return {}
    try:
        data = yaml.safe_load(str(text))
    except yaml.YAMLError as err:
        raise YAMLError(f"invalid YAML: {err}") from err
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise YAMLError("expected a mapping of keys to values")
    return {str(key): value for key, value in data.items()}


def dump_mapping(values: dict[str, Any]) -> str:
    """Render a mapping as YAML text for the editor (legacy migration path)."""
    if not values:
        return ""
    return yaml.safe_dump(values, sort_keys=False, allow_unicode=True).strip()
