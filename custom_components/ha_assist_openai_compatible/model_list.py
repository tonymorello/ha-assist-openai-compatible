"""Model discovery for an OpenAI-compatible endpoint.

OpenAI's catalog hardcodes model names and feature-support lists, which is useless against a proxy or a
self-hosted server serving entirely different names. This asks the endpoint
what it actually serves, so the config flow can offer a dropdown instead of
a free-text box the user has to get exactly right.

Kept as its own module so it stays independently maintainable.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import openai

from homeassistant.helpers.selector import (
    SelectSelector,
    SelectSelectorConfig,
    SelectSelectorMode,
)

from .const import LOGGER

DEFAULT_TIMEOUT = 10.0


async def _list_model_page(
    client: openai.AsyncOpenAI, *, timeout: float = DEFAULT_TIMEOUT
) -> Any:
    """Return the endpoint's raw /v1/models page, or None if it can't answer.

    Model discovery is a convenience: an endpoint that serves /v1/responses
    but not /v1/models, or a key scoped so narrowly it cannot enumerate, must
    still be configurable by typing a model name in by hand.
    """
    try:
        # max_retries=0: the SDK otherwise retries with backoff, and this call
        # runs while the user waits on a config-flow dialog. Discovery is a
        # convenience with a free-text fallback, so one quick attempt is the
        # right trade -- retrying would just stall the form.
        return await client.with_options(
            max_retries=0, timeout=timeout
        ).models.list()
    except openai.OpenAIError as err:
        LOGGER.debug("Could not list models: %s", err)
        return None
    except Exception:  # noqa: BLE001 - see below
        # Deliberately broad. This runs inside a config-flow form and has a
        # working fallback (a free-text model field), so nothing it can raise
        # justifies taking the dialog down: a proxy may return a payload the
        # SDK cannot parse, and the failure modes of arbitrary
        # OpenAI-compatible servers are not enumerable in advance.
        LOGGER.debug("Unexpected error listing models", exc_info=True)
        return None


def _model_ids(page: Any) -> list[str]:
    """Return the page's model ids, sorted and de-duplicated."""
    return sorted({model.id for model in page.data if getattr(model, "id", None)})


async def async_fetch_model_ids(
    client: openai.AsyncOpenAI, *, timeout: float = DEFAULT_TIMEOUT
) -> list[str]:
    """Return the endpoint's model ids, sorted and de-duplicated.

    Empty if the endpoint cannot or will not list them.
    """
    page = await _list_model_page(client, timeout=timeout)
    if page is None:
        return []
    return _model_ids(page)


def _capabilities(model: Any) -> Mapping[str, Any] | None:
    """Return a model entry's capability map, or None if it advertises none.

    Capability objects are not part of the OpenAI model schema; the SDK keeps
    unknown fields either as an attribute or in model_extra depending on the
    version, so look in both places. Anything that is not a mapping is not a
    capability advertisement.
    """
    caps = getattr(model, "capabilities", None)
    if not isinstance(caps, Mapping):
        extra = getattr(model, "model_extra", None)
        caps = extra.get("capabilities") if isinstance(extra, Mapping) else None
    return caps if isinstance(caps, Mapping) else None


async def _fetch_capability_model_ids(
    client: openai.AsyncOpenAI, capability: str, *, timeout: float = DEFAULT_TIMEOUT
) -> list[str]:
    """Return model ids the endpoint tags with a capability, sorted.

    Servers that describe their models at all (llama-swap does) tag engines
    with capability booleans like `audio_speech` or `audio_transcription`.
    When any model advertises capabilities, offer only those claiming the
    requested one: a text model in an audio picker is a guaranteed error on
    first use. When none advertise capabilities (api.openai.com, older
    proxies), filtering would hide every candidate, so offer all of them.
    """
    page = await _list_model_page(client, timeout=timeout)
    if page is None:
        return []
    if not any(_capabilities(model) is not None for model in page.data):
        return _model_ids(page)
    return sorted(
        {
            model.id
            for model in page.data
            if (caps := _capabilities(model)) and caps.get(capability)
        }
    )


async def async_fetch_audio_model_ids(
    client: openai.AsyncOpenAI, *, timeout: float = DEFAULT_TIMEOUT
) -> list[str]:
    """Return the endpoint's TTS-capable model ids, sorted and de-duplicated."""
    return await _fetch_capability_model_ids(client, "audio_speech", timeout=timeout)


async def async_fetch_transcription_model_ids(
    client: openai.AsyncOpenAI, *, timeout: float = DEFAULT_TIMEOUT
) -> list[str]:
    """Return the endpoint's STT-capable model ids, sorted and de-duplicated.

    llama-swap reports audio->text models as `audio_transcriptions` (plural;
    see internal/server/api.go). An untagged registry offers everything: a
    transcription server has no capability surface to auto-discover, so
    hiding an untagged whisper would be wrong, not strict.
    """
    return await _fetch_capability_model_ids(
        client, "audio_transcriptions", timeout=timeout
    )


async def async_fetch_image_model_ids(
    client: openai.AsyncOpenAI, *, timeout: float = DEFAULT_TIMEOUT
) -> list[str]:
    """Return the endpoint's image-generation-capable model ids."""
    return await _fetch_capability_model_ids(
        client, "image_generation", timeout=timeout
    )


def _advertises(model: Any) -> bool:
    """Return whether a model entry describes itself at all.

    Two registries describe capabilities differently: llama-swap sends a
    `capabilities` map, and LiteLLM sends a top-level `mode` string
    ("decisions", "audio_transcriptions", ...). Either counts as describing.
    """
    if _capabilities(model) is not None:
        return True
    mode = getattr(model, "mode", None)
    if not isinstance(mode, str):
        extra = getattr(model, "model_extra", None)
        mode = extra.get("mode") if isinstance(extra, Mapping) else None
    return isinstance(mode, str)


def _claims_decisions(model: Any) -> bool:
    """Return whether a model entry advertises decision-model answering."""
    if (caps := _capabilities(model)) and caps.get("decisions"):
        return True
    mode = getattr(model, "mode", None)
    if not isinstance(mode, str):
        extra = getattr(model, "model_extra", None)
        mode = extra.get("mode") if isinstance(extra, Mapping) else None
    return mode == "decisions"


async def async_fetch_decision_model_ids(
    client: openai.AsyncOpenAI, *, timeout: float = DEFAULT_TIMEOUT
) -> list[str]:
    """Return the endpoint's decision-model-capable ids, sorted and unique.

    Same semantics as the other capability filters: a registry that describes
    its models at all is filtered to those claiming `decisions` (llama-swap's
    capability tag or LiteLLM's model mode), because offering a chat model to
    an evaluator guarantees a failure on first use. A registry that describes
    nothing stays unfiltered -- a hand-typed model name remains valid.
    """
    page = await _list_model_page(client, timeout=timeout)
    if page is None:
        return []
    if not any(_advertises(model) for model in page.data):
        return _model_ids(page)
    return sorted(
        {model.id for model in page.data if _claims_decisions(model)}
    )


def model_field(model_ids: list[str]) -> Any:
    """Return a schema field for choosing a model.

    A dropdown of what the endpoint advertises when that is known, otherwise a
    plain string field. The dropdown accepts a typed-in value too, since an
    endpoint may route a model it does not list (LiteLLM wildcard routes, for
    instance).
    """
    if not model_ids:
        return str

    return SelectSelector(
        SelectSelectorConfig(
            options=model_ids,
            custom_value=True,
            mode=SelectSelectorMode.DROPDOWN,
            sort=True,
        )
    )


def default_model(model_ids: list[str]) -> str:
    """Return the model to preselect for a new endpoint.

    This layer assumes no vendor: the preselect is simply the first model the
    endpoint advertises. When discovery told us nothing there is no default --
    the field is free-text and the user names their own model.
    """
    if not model_ids:
        return ""
    return model_ids[0]
