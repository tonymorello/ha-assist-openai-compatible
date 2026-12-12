"""Voice discovery for an OpenAI-compatible TTS endpoint.

The OpenAI API has no route for enumerating voices, so OpenAI-shaped TTS entities
inherit a hardcoded voice list -- useless against a self-hosted engine whose
speakers have entirely different names (qwentts.cpp registers cloned voices at
runtime, llama.cpp ships its own, and none of them are "Marin").

Endpoints that follow the emerging convention answer
GET /v1/audio/voices?model=<id> with {"model": ..., "voices": [...]}. The
model rides as a query parameter so a multiplexing proxy (llama-swap) can
route the request to the right backend -- a bare GET cannot identify one.

Kept as its own module so it stays independently maintainable.
"""

from __future__ import annotations

import openai

from .const import LOGGER

DEFAULT_TIMEOUT = 10.0


def _voices_url(client: openai.AsyncOpenAI) -> str:
    """Absolute URL for the voice registry, under the client's /v1 prefix.

    Resolved from the SDK's own base_url rather than the httpx client's: HA
    core constructs the OpenAI client with a shared httpx client
    (http_client=get_async_client(hass)), and the SDK does not push its
    base_url onto a client it was handed -- a relative path would resolve to
    nothing there. The trailing slash matters: per RFC 3986 a base of
    ".../v1" without one lets the relative reference replace "v1" instead of
    appending under it.

    Returned as a string, not an httpx.URL: the SDK may import a different
    httpx generation than the runtime (the classes are distinct), and a plain
    URL string is accepted by both.
    """
    base = client.base_url
    if not base.path.endswith("/"):
        base = base.copy_with(path=base.path + "/")
    return str(base.join("audio/voices"))


async def async_fetch_voices(
    client: openai.AsyncOpenAI, model: str, *, timeout: float = DEFAULT_TIMEOUT
) -> list[str] | None:
    """Return the voices an endpoint serves for `model`.

    None means the endpoint did not answer -- a server without the route
    (api.openai.com among them), an unreachable proxy, a payload that is not
    the documented shape. Callers should keep whatever registry they already
    have in that case; an empty list is a real answer: the model serves no
    selectable voices.
    """
    try:
        # The SDK has no typed route for this path, so borrow its underlying
        # httpx client -- but pass the Authorization header explicitly: the
        # SDK injects api_key per request in its own request builder, so a
        # bare _client.get() carries no auth. (Unverified against backends
        # that require it until LiteLLM exposed the gap.) The URL must be
        # built from the SDK's own base_url, not resolved against the httpx
        # client: HA core constructs the client with a shared httpx client
        # (http_client=get_async_client(hass)), and the SDK does not push its
        # base_url onto a client it was handed -- relative paths would resolve
        # to nothing there. The SDK normalizes base_url to a trailing slash,
        # so join appends under the /v1 prefix rather than replacing it.
        response = await client._client.get(
            _voices_url(client),
            params={"model": model},
            headers={"Authorization": f"Bearer {client.api_key}"},
            timeout=timeout,
        )
        response.raise_for_status()
        payload = response.json()
    except Exception:  # noqa: BLE001 - discovery is a convenience, see above
        LOGGER.debug("Could not list voices for model %s", model, exc_info=True)
        return None

    voices = payload.get("voices") if isinstance(payload, dict) else None
    if not isinstance(voices, list):
        return None
    return sorted({voice for voice in voices if isinstance(voice, str) and voice})
