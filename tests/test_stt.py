"""The STT entity keeps the side-channel the endpoint attaches.

Wisp's adapter merges {speaker, confidence} into the transcription JSON body.
The plugin must store them -- and the transcription text -- on the entity so
voice prompts can read state_attr for THIS utterance.
"""

from collections.abc import AsyncIterable
from unittest.mock import AsyncMock

from homeassistant.components import stt
from homeassistant.config_entries import ConfigSubentryData
from homeassistant.const import CONF_API_KEY
from homeassistant.core import HomeAssistant
from openai.types.audio import Transcription

from custom_components.ha_assist_openai_compatible.const import (
    CONF_BASE_URL,
    CONF_CHAT_MODEL,
    CONF_CUSTOM_HEADERS,
    CONF_REQUEST_PARAMETERS,
    DOMAIN,
    RECOMMENDED_STT_OPTIONS,
)
from custom_components.ha_assist_openai_compatible.stt import OpenAISTTEntity

from .conftest import TEST_BASE_URL

from pytest_homeassistant.common import MockConfigEntry

METADATA = stt.SpeechMetadata(
    language="en-US",
    format=stt.AudioFormats.WAV,
    codec=stt.AudioCodecs.PCM,
    bit_rate=stt.AudioBitRates.BITRATE_16,
    sample_rate=stt.AudioSampleRates.SAMPLERATE_16000,
    channel=stt.AudioChannels.CHANNEL_MONO,
)


def _stt_entity(
    hass: HomeAssistant,
    response: Transcription,
    *,
    entry_data: dict | None = None,
    subentry_data: dict | None = None,
) -> OpenAISTTEntity:
    """Build an STT entity whose client answers with `response`."""
    entry = MockConfigEntry(
        title="OpenAI",
        domain=DOMAIN,
        data={
            CONF_API_KEY: "***",
            CONF_BASE_URL: TEST_BASE_URL,
            **(entry_data or {}),
        },
        version=2,
        minor_version=7,
        subentries_data=[
            ConfigSubentryData(
                data={
                    **dict(RECOMMENDED_STT_OPTIONS),
                    CONF_CHAT_MODEL: "whisper-medium-en",
                    **(subentry_data or {}),
                },
                subentry_type="stt",
                title="Whisper",
                unique_id=None,
            ),
        ],
    )
    entry.add_to_hass(hass)
    entry.runtime_data = AsyncMock()
    entry.runtime_data.audio.transcriptions.create = AsyncMock(
        return_value=response
    )
    subentry = list(entry.subentries.values())[0]
    entity = OpenAISTTEntity(entry, subentry)
    # The entity writes state after processing; give it a writable identity.
    entity.hass = hass
    entity.entity_id = "stt.whisper_test"
    return entity


async def _process(entity: OpenAISTTEntity) -> stt.SpeechResult:
    async def stream() -> AsyncIterable[bytes]:
        yield b"RIFFfakeaudio"

    return await entity.async_process_audio_stream(METADATA, stream())


async def test_side_channel_fields_land_on_the_entity(
    hass: HomeAssistant,
) -> None:
    """Endpoint fields appear at attribute root, under the endpoint's names."""
    entity = _stt_entity(
        hass,
        Transcription(
            text=" Turn on the island. ",
            model="whisper-medium-en",
            speaker="tony",
            confidence=0.609,
        ),
    )
    result = await _process(entity)
    assert result.result is stt.SpeechResultState.SUCCESS
    assert entity.extra_state_attributes == {
        "text": " Turn on the island. ",
        "model": "whisper-medium-en",
        "speaker": "tony",
        "confidence": 0.609,
    }


async def test_plain_endpoint_keeps_text_and_null_speaker(
    hass: HomeAssistant,
) -> None:
    """A stock OpenAI endpoint has no side-channel: its attributes are its
    payload only. Consumers of a field the endpoint never emitted read None."""
    entity = _stt_entity(
        hass,
        Transcription(text="hello", model="gpt-4o-transcribe"),
    )
    result = await _process(entity)
    assert result.result is stt.SpeechResultState.SUCCESS
    attrs = entity.extra_state_attributes
    assert attrs == {"text": "hello", "model": "gpt-4o-transcribe"}
    assert "speaker" not in attrs and "confidence" not in attrs


async def test_arbitrary_endpoint_fields_are_published_verbatim(
    hass: HomeAssistant,
) -> None:
    """No field names are hardcoded in the adapter: an endpoint emitting its
    own custom fields gets them on ``response`` untouched, whatever they are."""
    segments = [
        {"speaker": "Unknown", "text": "Oh."},
        {"speaker": "Tony", "text": "Play lullaby music for Navea."},
    ]
    entity = _stt_entity(
        hass,
        Transcription(
            text="[Unknown] Oh.\n[Tony] Play lullaby music for Navea.",
            model="voicepipe-cohere",
            speaker="tony",
            confidence=0.543,
            segments=segments,
            emotion="neutral",
            words=[{"word": "Play", "start": 0.0}],
        ),
    )
    result = await _process(entity)
    assert result.result is stt.SpeechResultState.SUCCESS
    attrs = entity.extra_state_attributes
    assert attrs["segments"] == segments
    assert attrs["emotion"] == "neutral"
    assert attrs["words"] == [{"word": "Play", "start": 0.0}]
    assert attrs["speaker"] == "tony"
    assert attrs["confidence"] == 0.543


async def test_reserved_attribute_names_are_dropped(
    hass: HomeAssistant,
) -> None:
    """An endpoint field named after Home Assistant's own entity API is
    dropped (with a debug log) instead of shadowing the entity."""
    entity = _stt_entity(
        hass,
        Transcription(
            text="hello",
            model="voicepipe",
            friendly_name="Endpoint Wins",
            icon="mdi:robot",
        ),
    )
    result = await _process(entity)
    assert result.result is stt.SpeechResultState.SUCCESS
    attrs = entity.extra_state_attributes
    assert attrs["text"] == "hello"
    assert "friendly_name" not in attrs
    assert "icon" not in attrs


async def test_state_is_written_after_processing(
    hass: HomeAssistant,
) -> None:
    """Core writes entity state BEFORE async_process_audio_stream runs, so the
    state machine would otherwise always carry the PREVIOUS utterance's
    attributes. The entity must write state itself after storing the fresh
    side-channel fields. (Live bug 2026-12-02: entity showed last speaker.)"""
    entity = _stt_entity(
        hass,
        Transcription(
            text=" Can you recognize the sound of my voice? ",
            model="whisper-medium-en",
            speaker="tony",
            confidence=0.708,
        ),
    )
    writes = []
    entity.async_write_ha_state = lambda: writes.append(
        dict(entity.extra_state_attributes)
    )
    result = await _process(entity)
    assert result.result is stt.SpeechResultState.SUCCESS
    assert len(writes) == 1, "entity must re-write state after processing"
    assert writes[0] == {
        "text": " Can you recognize the sound of my voice? ",
        "model": "whisper-medium-en",
        "speaker": "tony",
        "confidence": 0.708,
    }


async def test_custom_headers_merge_over_provider_on_transcription(
    hass: HomeAssistant,
) -> None:
    """Provider and profile headers reach the transcription request; the
    profile wins by name (HTTP names are case-insensitive)."""
    entity = _stt_entity(
        hass,
        Transcription(text="hello", model="whisper-medium-en"),
        entry_data={CONF_CUSTOM_HEADERS: ["x-tenant=acme", "x-keep=on"]},
        subentry_data={CONF_CUSTOM_HEADERS: "X-Tenant: nova"},
    )
    await _process(entity)
    headers = entity.entry.runtime_data.audio.transcriptions.create.call_args.kwargs[
        "extra_headers"
    ]
    assert headers == {"x-tenant": "nova", "x-keep": "on"}


async def test_no_headers_sends_no_extra_headers(
    hass: HomeAssistant,
) -> None:
    """The common case stays untouched: no extra_headers key at all."""
    entity = _stt_entity(
        hass, Transcription(text="hello", model="voicepipe")
    )
    await _process(entity)
    kwargs = entity.entry.runtime_data.audio.transcriptions.create.call_args.kwargs
    assert "extra_headers" not in kwargs


async def test_request_parameters_reach_transcription_body(
    hass: HomeAssistant,
) -> None:
    """The profile's YAML request parameters ride the transcription body via
    extra_body — e.g. `text_mode: annotated` selects the audio endpoint's
    speaker-attributed view (feature 2026-12-21, mirroring the TTS profile;
    vocabulary renamed from `style` on 2026-12-23)."""
    entity = _stt_entity(
        hass,
        Transcription(text="hello", model="voicepipe"),
        subentry_data={CONF_REQUEST_PARAMETERS: "text_mode: annotated"},
    )
    await _process(entity)
    body = entity.entry.runtime_data.audio.transcriptions.create.call_args.kwargs[
        "extra_body"
    ]
    assert body == {"text_mode": "annotated"}


async def test_no_parameters_sends_no_extra_body(
    hass: HomeAssistant,
) -> None:
    """The common case stays untouched: no extra_body key without a chat
    session and without stored parameters."""
    entity = _stt_entity(hass, Transcription(text="hello", model="voicepipe"))
    await _process(entity)
    kwargs = entity.entry.runtime_data.audio.transcriptions.create.call_args.kwargs
    assert "extra_body" not in kwargs
