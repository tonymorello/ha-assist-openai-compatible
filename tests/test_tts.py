"""The TTS entity offers what the endpoint reports at load, not what OpenAI ships.

The registry is fetched when the platform sets up, so a subentry created
before the feature existed -- or a voice cloned after configuration -- appears
after a reload with no user action. The registry captured by the config flow
is the fallback for endpoints that never answer.
"""

from unittest.mock import AsyncMock, patch

from homeassistant.components.tts import ATTR_VOICE
from homeassistant.config_entries import ConfigSubentryData
from homeassistant.const import CONF_API_KEY
from homeassistant.core import HomeAssistant
from homeassistant.setup import async_setup_component

from custom_components.local_openai_compatible.const import (
    CONF_BASE_URL,
    CONF_CHAT_MODEL,
    CONF_TTS_VOICES,
    DOMAIN,
    RECOMMENDED_TTS_OPTIONS,
)

from pytest_homeassistant_custom_component.common import MockConfigEntry

from .conftest import TEST_BASE_URL

FETCH = "custom_components.local_openai_compatible.tts.async_fetch_voices"


def _tts_entry(hass: HomeAssistant, *, stored_voices: list[str] | None) -> MockConfigEntry:
    """Mock a config entry whose TTS subentry has (or has not) a stored registry."""
    data: dict = dict(RECOMMENDED_TTS_OPTIONS)
    data[CONF_CHAT_MODEL] = "qwen3-tts-clone"
    if stored_voices is not None:
        data[CONF_TTS_VOICES] = stored_voices
    entry = MockConfigEntry(
        title="OpenAI",
        domain=DOMAIN,
        data={CONF_API_KEY: "***", CONF_BASE_URL: TEST_BASE_URL},
        version=2,
        minor_version=7,
        subentries_data=[
            ConfigSubentryData(
                data=data,
                subentry_type="tts",
                title="Janet TTS",
                unique_id=None,
            ),
        ],
    )
    entry.add_to_hass(hass)
    return entry


async def _setup(hass: HomeAssistant, *, fetched: list[str] | None) -> AsyncMock:
    """Set the integration up with the voice route answering `fetched`."""
    fetch = AsyncMock(return_value=fetched)
    with (
        patch("openai.resources.models.AsyncModels.list", new_callable=AsyncMock),
        patch(FETCH, fetch),
    ):
        assert await async_setup_component(hass, DOMAIN, {})
        await hass.async_block_till_done()
    return fetch


async def test_entity_offers_the_registry_fetched_at_load(hass: HomeAssistant) -> None:
    """A subentry with no stored registry gets the endpoint's live one."""
    _tts_entry(hass, stored_voices=None)
    fetch = await _setup(hass, fetched=["janet", "jinx", "zara"])

    entity = hass.data["tts"].get_entity("tts.janet_tts")
    assert entity is not None

    voices = entity.async_get_supported_voices("en-US")
    assert [voice.voice_id for voice in voices] == ["janet", "jinx", "zara"]
    assert [voice.name for voice in voices] == ["Janet", "Jinx", "Zara"]
    assert entity.default_options[ATTR_VOICE] == "janet"

    # The fetch rides on the subentry's model, not a guessed one.
    assert fetch.await_args is not None
    assert fetch.await_args.args[1] == "qwen3-tts-clone"


async def test_stored_registry_is_the_fallback_when_endpoint_silent(
    hass: HomeAssistant,
) -> None:
    """An unreachable endpoint keeps the registry captured at config time."""
    _tts_entry(hass, stored_voices=["janet", "zara"])
    await _setup(hass, fetched=None)

    entity = hass.data["tts"].get_entity("tts.janet_tts")
    assert entity is not None
    assert [voice.voice_id for voice in entity.async_get_supported_voices("en-US")] == [
        "janet",
        "zara",
    ]


async def test_neutral_default_is_the_last_fallback(hass: HomeAssistant) -> None:
    """Nothing fetched, nothing stored: the layer offers a single neutral
    default voice, since it has no opinion about any vendor's speakers."""
    _tts_entry(hass, stored_voices=None)
    await _setup(hass, fetched=None)

    entity = hass.data["tts"].get_entity("tts.janet_tts")
    assert entity is not None
    voices = entity.async_get_supported_voices("en-US")
    assert [voice.voice_id for voice in voices] == ["default"]
    assert [voice.name for voice in voices] == ["Default"]
    assert entity.default_options[ATTR_VOICE] == "default"
