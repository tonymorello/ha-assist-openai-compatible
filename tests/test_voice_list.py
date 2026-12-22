"""Voice discovery: turn GET /v1/audio/voices?model=<id> into a picker.

A hardcoded OpenAI voice list is meaningless against a
self-hosted engine serving entirely different names.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import openai
import pytest

from custom_components.ha_assist_openai_compatible.voice_list import async_fetch_voices


def _client(payload: object | None = None, *, error: Exception | None = None):
    """Return a stub AsyncOpenAI whose http client answers or raises."""
    client = MagicMock()
    client.base_url = httpx.URL("https://wisp.sosaria.co/v1")
    client.api_key = "sk-test"
    client._client = MagicMock()
    if error is not None:
        client._client.get = AsyncMock(side_effect=error)
    else:
        response = MagicMock()
        response.json = MagicMock(return_value=payload)
        response.raise_for_status = MagicMock()
        client._client.get = AsyncMock(return_value=response)
    return client


async def test_fetch_returns_sorted_unique_voices() -> None:
    """A registry can repeat a name; the picker should show it once."""
    client = _client({"model": "qwen3-tts-clone", "voices": ["zara", "janet", "zara"]})

    assert await async_fetch_voices(client, "qwen3-tts-clone") == ["janet", "zara"]


async def test_request_carries_the_model_as_a_query_param() -> None:
    """A multiplexing proxy can only route the call if the model rides along."""
    client = _client({"model": "x", "voices": ["zara"]})

    await async_fetch_voices(client, "qwen3-tts-clone", timeout=3.0)

    client._client.get.assert_called_once_with(
        "https://wisp.sosaria.co/v1/audio/voices",
        params={"model": "qwen3-tts-clone"},
        # Auth must be passed explicitly: the SDK injects api_key only in its
        # own request builder, and a bare _client.get() reaches the server
        # unauthenticated (regression: LiteLLM answered 401, silently falling
        # back to the OpenAI voice list).
        headers={"Authorization": "Bearer sk-test"},
        timeout=3.0,
    )


async def test_url_keeps_the_v1_prefix_under_the_base() -> None:
    """A leading slash would replace https://host/v1 rather than append to it."""
    client = _client({"model": "x", "voices": []})

    await async_fetch_voices(client, "m")

    url = client._client.get.call_args.args[0]
    assert url == "https://wisp.sosaria.co/v1/audio/voices"


async def test_shared_httpx_client_without_a_base_url_still_reaches_the_endpoint() -> None:
    """Regression: HA core hands the SDK a shared httpx client with no base_url.

    The SDK keeps its base_url on itself and does not push it onto a client it
    was handed, so a relative path resolves to nothing there. The fetch must
    ride on the SDK's own base_url and hit the real endpoint anyway.
    """
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(200, json={"model": "x", "voices": ["janet"]})

    shared = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    client = openai.AsyncOpenAI(
        base_url="https://wisp.sosaria.co/v1", api_key="x", http_client=shared
    )

    assert await async_fetch_voices(client, "x") == ["janet"]
    assert seen == ["https://wisp.sosaria.co/v1/audio/voices?model=x"]


async def test_empty_registry_is_a_real_answer() -> None:
    """A model that serves no voices is reported as such, not as a failure."""
    assert await async_fetch_voices(_client({"model": "x", "voices": []}), "x") == []


async def test_non_string_voices_are_dropped() -> None:
    client = _client({"model": "x", "voices": ["real", "", None, 7, "other"]})

    assert await async_fetch_voices(client, "x") == ["other", "real"]


@pytest.mark.parametrize(
    "payload",
    [None, "not a dict", {"model": "x"}, {"model": "x", "voices": None}, {"voices": "z"}],
)
async def test_unrecognised_payload_is_not_an_answer(payload: object) -> None:
    """Callers must keep their existing registry when the shape is wrong."""
    assert await async_fetch_voices(_client(payload), "x") is None


@pytest.mark.parametrize(
    "error",
    [
        httpx.HTTPStatusError("no route", request=MagicMock(), response=MagicMock()),
        httpx.ConnectError("down"),
        ValueError("not json"),
    ],
)
async def test_fetch_survives_an_endpoint_that_will_not_answer(error: Exception) -> None:
    """Voice discovery is a convenience; it must never break the config flow."""
    assert await async_fetch_voices(_client(error=error), "x") is None


async def test_fetch_does_not_retry() -> None:
    """This runs while the user waits on a dialog; retries would stall it."""
    client = _client({"model": "x", "voices": ["zara"]})

    await async_fetch_voices(client, "x")

    assert client._client.get.await_count == 1


def test_stub_shaped_payloads_are_readable() -> None:
    """Guard the SimpleNamespace path the model tests use for capability maps."""
    model = SimpleNamespace(
        id="m", model_extra={"capabilities": {"audio_speech": True}}
    )
    from custom_components.ha_assist_openai_compatible.model_list import _capabilities

    assert _capabilities(model) == {"audio_speech": True}