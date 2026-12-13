"""The TTS entity streams: chunks out as they arrive, sentences as they come.

Core's `TextToSpeechEntity.async_supports_streaming_input()` is defined by
whether the entity overrides `async_stream_tts_audio` -- so the override is
itself load-bearing behavior, and these tests pin it: streaming input is
offered, audio flows chunk-wise, the per-profile switches decide the shape,
and the pcm delivery gets a real WAV header so satellites' ffmpeg can read
it.
"""

import asyncio
from collections.abc import AsyncGenerator
import io
import wave
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from .conftest import TEST_BASE_URL
from homeassistant.components.tts import (
    ATTR_PREFERRED_FORMAT,
    TTSAudioRequest,
    TextToSpeechEntity,
)
from homeassistant.config_entries import ConfigSubentryData
from homeassistant.const import CONF_API_KEY
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.setup import async_setup_component

from custom_components.local_openai_compatible.const import (
    CONF_BASE_URL,
    CONF_CHAT_MODEL,
    CONF_TTS_STREAM_AUDIO,
    CONF_REQUEST_PARAMETERS,
    CONF_TTS_STREAM_SENTENCES,
    DOMAIN,
    RECOMMENDED_TTS_OPTIONS,
)
from custom_components.local_openai_compatible.pcm_wav import wav_header

from pytest_homeassistant_custom_component.common import MockConfigEntry

FETCH = "custom_components.local_openai_compatible.tts.async_fetch_voices"


def _tts_entry(hass: HomeAssistant) -> MockConfigEntry:
    data: dict = dict(RECOMMENDED_TTS_OPTIONS)
    data[CONF_CHAT_MODEL] = "qwen3-tts-clone"
    data[CONF_TTS_STREAM_AUDIO] = True
    data[CONF_TTS_STREAM_SENTENCES] = True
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


async def _setup(hass: HomeAssistant) -> None:
    _tts_entry(hass)
    with (
        patch("openai.resources.models.AsyncModels.list", new_callable=AsyncMock),
        patch(FETCH, AsyncMock(return_value=["janet"])),
    ):
        assert await async_setup_component(hass, DOMAIN, {})
        await hass.async_block_till_done()


class _StreamMock:
    """One speech API response as a chunked byte stream; records requests.

    ``statuses`` maps an input to an HTTP status (default 200), mirroring
    the real SDK surface where the stream exposes ``.response`` before any
    body bytes are read.
    """

    def __init__(
        self,
        per_request: dict[str, list[bytes]],
        statuses: dict[str, int] | None = None,
    ) -> None:
        self.requests: list[dict] = []
        self.per_request = per_request
        self.statuses = statuses or {}

    def create(self, **kwargs):  # noqa: ANN001, ANN002 -- test stand-in
        self.requests.append(kwargs)
        chunks = self.per_request.get(kwargs["input"], [b"A" * 64])
        status = self.statuses.get(kwargs["input"], 200)

        class _Resp:
            status_code = status

            async def aread(self) -> bytes:
                return b"".join(chunks)

        class _CM:
            def __init__(self) -> None:
                self.http_response = _Resp()

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

            async def iter_bytes(self):
                for chunk in chunks:
                    yield chunk

        return _CM()


def _entity(hass: HomeAssistant):  # noqa: ANN202 -- typed elsewhere
    return hass.data["tts"].get_entity("tts.janet_tts")


def _speech_mock(
    hass: HomeAssistant,
    per_request: dict[str, list[bytes]],
    statuses: dict[str, int] | None = None,
) -> _StreamMock:
    stream = _StreamMock(per_request, statuses)
    client = MagicMock()
    client.audio.speech.with_streaming_response.create = stream.create
    _entity(hass).entry.runtime_data = client
    return stream


def _request(chunks: list[str], options: dict | None = None) -> TTSAudioRequest:
    async def message_gen() -> AsyncGenerator[str, None]:
        for chunk in chunks:
            yield chunk

    return TTSAudioRequest(language="en-US", options=options or {}, message_gen=message_gen())


async def test_override_makes_streaming_input_available(hass: HomeAssistant) -> None:
    """Overriding async_stream_tts_audio is exactly what tells core we stream."""
    await _setup(hass)
    entity = _entity(hass)
    assert entity is not None
    assert entity.async_stream_tts_audio is not TextToSpeechEntity.async_stream_tts_audio
    assert entity.async_supports_streaming_input() is True


async def test_streaming_path_requests_stream_and_yields_chunks(hass: HomeAssistant) -> None:
    """mp3 with both switches on: one streamed request, bytes pass through."""
    await _setup(hass)
    # Bytes that really begin with an mp3 header: the entity trusts the
    # payload, not the requested format.
    audio_chunks = [b"ID3\x04\x00\x00\x00\x00\x00\x00" + b"M" * 92, b"P" * 100]
    stream = _speech_mock(hass, {"Hello world.": audio_chunks})

    response = await _entity(hass).async_stream_tts_audio(
        _request(["Hello world."])
    )
    assert response.extension == "mp3"
    data = b"".join([chunk async for chunk in response.data_gen])
    assert data == b"".join(audio_chunks)

    assert len(stream.requests) == 1
    kwargs = stream.requests[0]
    # Strict against the real SDK surface: an unexpected kwarg here was the
    # live bug (with_streaming_response does NOT take stream=).
    allowed = {"model", "voice", "input", "instructions", "speed", "response_format"}
    assert set(kwargs) <= allowed
    assert kwargs["response_format"] == "mp3"
    assert kwargs["model"] == "qwen3-tts-clone"
    assert kwargs["input"] == "Hello world."


async def test_pcm_delivery_gets_a_readable_wav_header(hass: HomeAssistant) -> None:
    """Satellites' ffmpeg has no pcm input: the entity wraps it in WAV."""
    await _setup(hass)
    samples = bytes(range(256)) * 4
    _speech_mock(hass, {"Numbers.": [samples[:512], samples[512:]]})

    response = await _entity(hass).async_stream_tts_audio(
        _request(["Numbers."], options={ATTR_PREFERRED_FORMAT: "pcm"})
    )
    assert response.extension == "wav"
    data = b"".join([chunk async for chunk in response.data_gen])

    with wave.open(io.BytesIO(data), "rb") as reader:
        assert reader.getframerate() == 24000
        assert reader.getnchannels() == 1
        assert reader.getsampwidth() == 2
        assert reader.readframes(reader.getnframes()) == samples


async def test_sentences_synthesize_as_they_arrive(hass: HomeAssistant) -> None:
    """With pipelining on, the first sentence is requested before the rest."""
    await _setup(hass)
    frame = b"\xff\xfb\x64\x00"  # MPEG-1 Layer III frame header
    per_request = {
        "One.": [b"ID3\x04\x00\x00\x00\x00\x00\x00" + frame + b"a1"],
        "Two. Three.": [frame + b"a2"],
        "One. Two. Three.": [b"whole"],
    }
    stream = _speech_mock(hass, per_request)

    async def slow_gen():
        yield "One. "
        await asyncio.sleep(0.3)
        yield "Two. "
        await asyncio.sleep(0.3)
        yield "Three."

    response = await _entity(hass).async_stream_tts_audio(
        TTSAudioRequest(language="en-US", options={}, message_gen=slow_gen())
    )
    data = b"".join([chunk async for chunk in response.data_gen])
    # Joined in arrival order as pure MPEG frames: the ID3 tag ahead of
    # the first frame is dropped, each clip's audio passes through, and
    # the first frame's sync is what the extension is reported from.
    assert response.extension == "mp3"
    assert data == frame + b"a1" + frame + b"a2"
    inputs = [req["input"] for req in stream.requests]
    assert inputs[0] == "One."
    assert len(stream.requests) >= 2


async def test_stream_switch_off_falls_back_to_one_whole_response(
    hass: HomeAssistant,
) -> None:
    """The escape hatch: the whole clip is delivered as one piece."""
    await _setup(hass)
    whole = b"ID3\x04\x00\x00\x00\x00\x00\x00full-clip"
    stream = _speech_mock(hass, {"Plain.": [whole]})

    # The switch can come from the profile or the request options; same path.
    response = await _entity(hass).async_stream_tts_audio(
        _request(["Plain."], options={CONF_TTS_STREAM_AUDIO: False})
    )
    assert response.extension == "mp3"
    data = b"".join([chunk async for chunk in response.data_gen])
    assert data == whole
    assert len(stream.requests) == 1


async def test_json_error_body_is_refused_not_cached(hass: HomeAssistant) -> None:
    """A 200 with a JSON body must raise, never poison the TTS cache."""
    await _setup(hass)
    _speech_mock(hass, {"Boom.": [b'{"error": "no audio"}']})

    # The first chunk is read before the response is handed over, so a
    # non-audio body fails at request time, not mid-cache.
    with pytest.raises(HomeAssistantError, match="JSON"):
        await _entity(hass).async_stream_tts_audio(_request(["Boom."]))


async def test_non_200_status_is_named_not_blurred(hass: HomeAssistant) -> None:
    """A routing 404 or concurrency 429 must reach the user as its status,
    not as the generic "JSON body instead of audio"."""
    await _setup(hass)
    _speech_mock(
        hass,
        {"Busy.": [b'{"error": {"message": "Too many requests"}}']},
        statuses={"Busy.": 429},
    )

    # The first chunk is read before the response is handed over, so a
    # non-200 status fails at request time, not mid-cache.
    with pytest.raises(HomeAssistantError, match="HTTP 429"):
        await _entity(hass).async_stream_tts_audio(_request(["Busy."]))


async def test_endpoint_answering_wav_to_an_mp3_request_is_reported_as_wav(
    hass: HomeAssistant,
) -> None:
    """The live bug: a wav-only endpoint ignored response_format=mp3 and
    answered with a WAV file anyway. The extension must follow the bytes —
    Home Assistant read the clip as mp3 and rejected it with
    'can't sync to MPEG frame'."""
    await _setup(hass)
    clip = wav_header(data_size=512) + bytes(range(256)) * 2
    _speech_mock(hass, {"Format probe.": [clip[:400], clip[400:]]})

    # No options: the profile's default format (mp3) is what gets requested.
    response = await _entity(hass).async_stream_tts_audio(_request(["Format probe."]))
    assert response.extension == "wav"
    data = b"".join([chunk async for chunk in response.data_gen])
    assert data == clip


async def test_atomic_pcm_clip_carries_a_real_wav_header(hass: HomeAssistant) -> None:
    """The non-streaming path (tts.say, timers, browser) reports wav, so the
    bytes must be a real WAV file with its true size — the live bug was a
    header-free PCM clip behind a wav extension."""
    await _setup(hass)
    samples = bytes(range(256)) * 4
    _speech_mock(hass, {"Numbers.": [samples[:512], samples[512:]]})

    extension, data = await _entity(hass).async_get_tts_audio(
        "Numbers.", "en-US", {ATTR_PREFERRED_FORMAT: "pcm"}
    )
    assert extension == "wav"
    with wave.open(io.BytesIO(data), "rb") as reader:
        assert reader.getframerate() == 24000
        assert reader.getnchannels() == 1
        assert reader.getsampwidth() == 2
        assert reader.getnframes() == len(samples) // 2
        assert reader.readframes(reader.getnframes()) == samples


async def _setup_with_params(hass: HomeAssistant, params: list[str] | str) -> _StreamMock:
    """A TTS subentry whose profile carries custom request parameters
    (YAML text, or a legacy pair list)."""
    data: dict = dict(RECOMMENDED_TTS_OPTIONS)
    data[CONF_CHAT_MODEL] = "qwen3-tts-clone"
    data[CONF_TTS_STREAM_AUDIO] = False
    data[CONF_TTS_STREAM_SENTENCES] = False
    data[CONF_REQUEST_PARAMETERS] = params
    entry = MockConfigEntry(
        title="OpenAI",
        domain=DOMAIN,
        data={CONF_API_KEY: "test-key", CONF_BASE_URL: TEST_BASE_URL},
        version=2,
        minor_version=7,
        subentries_data=[
            ConfigSubentryData(
                data=data,
                subentry_type="tts",
                title="Janet TTS",
                unique_id=None,
            )
        ],
    )
    entry.add_to_hass(hass)
    with (
        patch("openai.resources.models.AsyncModels.list", new_callable=AsyncMock),
        patch(FETCH, AsyncMock(return_value=["janet"])),
    ):
        assert await async_setup_component(hass, DOMAIN, {})
        await hass.async_block_till_done()
    return _speech_mock(hass, {"Hello world.": [b"A" * 64]})


async def test_custom_parameters_are_sent_typed_in_extra_body(
    hass: HomeAssistant,
) -> None:
    """Tuning requests reach the endpoint with their types preserved, merged
    into the speech body via extra_body — exactly like the chat profile."""
    stream = await _setup_with_params(
        hass, ["seed=42", "strict=True", "voice_style={{ 'warm' }}"]
    )
    entity = _entity(hass)
    response = await entity.async_stream_tts_audio(_request(["Hello world."]))
    async for _ in response.data_gen:
        pass
    assert len(stream.requests) == 1
    assert stream.requests[0]["extra_body"] == {
        "seed": 42,
        "strict": True,
        "voice_style": "warm",
    }


async def test_voice_specific_parameters_switch_on_selected_voice(
    hass: HomeAssistant,
) -> None:
    """One endpoint, two speakers: the parameter template sees the voice
    selected for this request, so per-voice tuning needs no second entry.
    Rendered numbers keep their types."""
    params = (
        'temperature: "{{ 0.9 if voice == \'jinx\' else 0.7 }}"\n'
        'seed: "{% if voice == \'jinx\' %}13{% else %}42{% endif %}"\n'
    )
    stream = await _setup_with_params(hass, params)
    entity = _entity(hass)
    for voice in ("jinx", "janet"):
        response = await entity.async_stream_tts_audio(
            _request(["Hello world."], {"voice": voice})
        )
        async for _ in response.data_gen:
            pass
    assert [r["extra_body"] for r in stream.requests] == [
        {"temperature": 0.9, "seed": 13},
        {"temperature": 0.7, "seed": 42},
    ]


async def test_profile_without_parameters_sends_no_extra_body(
    hass: HomeAssistant,
) -> None:
    """Unset means absent: no empty dict rides along on every request."""
    await _setup(hass)
    stream = _speech_mock(hass, {"Hello world.": [b"A" * 64]})
    response = await _entity(hass).async_stream_tts_audio(
        _request(["Hello world."])
    )
    async for _ in response.data_gen:
        pass
    assert "extra_body" not in stream.requests[0]


async def test_broken_template_fails_before_the_request(
    hass: HomeAssistant,
) -> None:
    """A half-rendered body must not reach the endpoint."""
    stream = await _setup_with_params(hass, ["seed={{ 1 +"])
    entity = _entity(hass)
    with pytest.raises(HomeAssistantError, match="Failed to render request parameter"):
        options = dict(entity.default_options)
        options[CONF_CHAT_MODEL] = "qwen3-tts-clone"
        options[CONF_REQUEST_PARAMETERS] = ["seed={{ 1 +"]
        gen = entity._synthesize(options, "Hello world.", "mp3")
        await gen.__anext__()
    assert stream.requests == []
