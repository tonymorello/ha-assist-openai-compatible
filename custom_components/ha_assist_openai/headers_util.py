"""Custom HTTP headers: rendering and merge, shared by every endpoint entity.

The provider (config entry) and each endpoint profile can both define headers
as YAML mappings. The request-time merge honors HTTP semantics: header names
are case-insensitive, so a profile header overrides a provider header of the
same spelling-insensitively (keeping the provider's spelling), and an empty
profile value drops the inherited header instead of sending it empty.

Values may be Jinja templates. Where a request has a conversation,
``conversation_id`` is in scope; a template error logs a warning and yields
an empty value for that header rather than failing the request. Integration-
managed headers (e.g. ``x-session-id``) are applied by the caller after this
merge unless the user deliberately set that name, which then wins.
"""

from __future__ import annotations

import logging
from typing import Any

from homeassistant.core import HomeAssistant
from homeassistant.helpers import template

from .yaml_util import parse_mapping

_LOGGER = logging.getLogger(__name__)


def _render_map(
    hass: HomeAssistant, raw: Any, conversation_id: str | None
) -> dict[str, str]:
    rendered: dict[str, str] = {}
    for key, value in parse_mapping(raw).items():
        if value is None:
            # YAML `key:` with no value means an empty header — the
            # profile-level drop signal — not the string "None".
            rendered[key] = ""
            continue
        if not isinstance(value, str):
            # HTTP headers are strings; YAML scalars (numbers, bools) are
            # sent as their text form.
            rendered[key] = str(value)
            continue
        if "{" not in value:
            rendered[key] = value
            continue
        try:
            result = template.Template(value, hass).async_render(
                {"conversation_id": conversation_id},
                parse_result=False,
            )
        except Exception as err:  # noqa: BLE001 - per-header fallback by design
            _LOGGER.warning("Error rendering custom header '%s': %s", key, err)
            rendered[key] = ""
        else:
            rendered[key] = str(result)
    return rendered


def render_merged_headers(
    hass: HomeAssistant,
    entry_raw: Any,
    profile_raw: Any,
    conversation_id: str | None = None,
) -> dict[str, str]:
    """Provider headers, overridden by the profile's own.

    An empty profile value drops the inherited header; a profile header the
    provider does not have is added as written. Returns an empty dict when
    neither side defines anything, so callers send no ``extra_headers`` at
    all in the common case.
    """
    merged = _render_map(hass, entry_raw, conversation_id)
    if not (profile_map := _render_map(hass, profile_raw, conversation_id)):
        return merged
    by_lowered = {key.lower(): key for key in merged}
    for key, value in profile_map.items():
        inherited = by_lowered.get(key.lower())
        if value == "":
            if inherited is not None:
                merged.pop(inherited)
                by_lowered.pop(key.lower(), None)
        elif inherited is not None:
            # Override under the provider's original spelling: one header,
            # one name, the profile's value.
            merged[inherited] = value
        else:
            merged[key] = value
            by_lowered[key.lower()] = key
    return merged
