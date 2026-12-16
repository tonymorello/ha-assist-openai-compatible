"""Text to speech support for an OpenAI-shaped endpoint."""

from collections.abc import AsyncGenerator, Mapping
import logging
import re
from typing import TYPE_CHECKING, Any, override

# openai.resources.audio resolves lazily on the first client.audio access.
# That resolution is a blocking import, so it is triggered here — during
# integration setup — instead of inside the event loop on the first speech
# request.
import openai.resources.audio  # noqa: F401 -- imported for its side effect
from openai import OpenAIError
from propcache.api import cached_property

from homeassistant.components.tts import (
    ATTR_PREFERRED_FORMAT,
    ATTR_VOICE,
    TextToSpeechEntity,
    TTSAudioRequest,
    TTSAudioResponse,
    TtsAudioType,
    Voice,
)
from homeassistant.config_entries import ConfigSubentry
from homeassistant.const import CONF_PROMPT
from homeassistant.core import HomeAssistant, callback
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from .const import (
    CONF_CHAT_MODEL,
    CONF_TTS_NORMALIZE_TEXT,
    CONF_TTS_SPEED,
    CONF_TTS_STREAM_AUDIO,
    CONF_TTS_STREAM_SENTENCES,
    CONF_TTS_VOICES,
    CONF_TTS_WORD_SUBSTITUTIONS,
    DEFAULT_TTS_NORMALIZE_TEXT,
    DEFAULT_TTS_STREAM_AUDIO,
    DEFAULT_TTS_STREAM_SENTENCES,
    RECOMMENDED_TTS_SPEED,
)
from .entity import OpenAIBaseLLMEntity
from .pcm_wav import delivery_format, pcm_as_wav, sniff_audio, wav_header
from .tts_normalize import normalize_for_tts
from .tts_streaming import PIPELINEABLE_FORMATS, pipelined_audio_stream
from .voice_list import async_fetch_voices
from .yaml_util import parse_mapping

if TYPE_CHECKING:
    from . import OpenAIConfigEntry

_LOGGER = logging.getLogger(__name__)

PARALLEL_UPDATES = 0

# Pronunciation notation already present in the text is passed through
# untouched: substitutions apply to prose, never inside bracketed spans.
_TAG_SPAN_RE = re.compile(r"(\[[^\]]*\])")


def _notation(value: Any) -> str:
    """Render a replacement value as text.

    YAML parses an unquoted ``[N AH0 V EY1 AH0]`` as a flow sequence; join
    such lists back into bracket notation so the value reaches the endpoint
    exactly as it was typed, quoted or not.
    """
    if isinstance(value, list):
        return "[" + " ".join(str(item) for item in value) + "]"
    return str(value)


def _apply_word_substitutions(text: str, substitutions: Mapping[str, Any]) -> str:
    """Replace configured words with pronunciation notation.

    Matching is case-insensitive and anchored to whole words, so a key never
    fires inside another word. Longer keys are tried first, and replacement
    text is never rescanned -- a value containing notation cannot feed a
    second substitution. Segments already inside brackets are verbatim.
    """
    pairs = sorted(
        (
            (str(key), _notation(value))
            for key, value in substitutions.items()
            if str(key).strip() and _notation(value).strip()
        ),
        key=lambda pair: len(pair[0]),
        reverse=True,
    )
    if not pairs:
        return text
    alternatives = []
    for key, _value in pairs:
        escaped = re.escape(key)
        if key[0].isalnum():
            escaped = rf"\b{escaped}"
        if key[-1].isalnum():
            escaped = rf"{escaped}\b"
        alternatives.append(escaped)
    pattern = re.compile("|".join(alternatives), re.IGNORECASE)
    lowered = {key.lower(): value for key, value in pairs}

    def _replace(match: re.Match[str]) -> str:
        return lowered[match.group(0).lower()]

    # re.split with a capturing group alternates: even segments are prose,
    # odd segments are bracketed spans kept verbatim.
    parts: list[str] = []
    for index, segment in enumerate(_TAG_SPAN_RE.split(text)):
        parts.append(segment if index % 2 else pattern.sub(_replace, segment))
    return "".join(parts)


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: OpenAIConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up TTS entities."""
    client = config_entry.runtime_data
    for subentry in config_entry.subentries.values():
        if subentry.subentry_type != "tts":
            continue

        # Ask the endpoint for its voice registry on every load, so a
        # subentry created before the registry existed -- or a voice cloned
        # after it was configured -- appears at the next reload without any
        # user action. The registry captured at config time is the fallback
        # for endpoints that do not answer.
        voices = await async_fetch_voices(client, subentry.data.get(CONF_CHAT_MODEL, ""))
        if voices is None:
            voices = subentry.data.get(CONF_TTS_VOICES)

        _LOGGER.info(
            "TTS %s: offering %d voices from %s",
            subentry.title,
            len(voices) if voices else len(OpenAITTSEntity._supported_voices),
            "endpoint"
            if voices
            else "stored-registry"
            if subentry.data.get(CONF_TTS_VOICES)
            else "no-registry-fallback",
        )

        async_add_entities(
            [OpenAITTSEntity(config_entry, subentry, voices)],
            config_subentry_id=subentry.subentry_id,
        )


class OpenAITTSEntity(TextToSpeechEntity, OpenAIBaseLLMEntity):
    """OpenAI TTS entity."""

    _attr_supported_options = [ATTR_VOICE, ATTR_PREFERRED_FORMAT]
    # https://platform.openai.com/docs/guides/text-to-speech#supported-languages
    # The model may also generate the audio in different
    # languages but with lower quality
    _attr_supported_languages = [
        "af-ZA",  # Afrikaans
        "ar-SA",  # Arabic
        "hy-AM",  # Armenian
        "az-AZ",  # Azerbaijani
        "be-BY",  # Belarusian
        "bs-BA",  # Bosnian
        "bg-BG",  # Bulgarian
        "ca-ES",  # Catalan
        "zh-CN",  # Chinese (Mandarin)
        "hr-HR",  # Croatian
        "cs-CZ",  # Czech
        "da-DK",  # Danish
        "nl-NL",  # Dutch
        "en-US",  # English
        "et-EE",  # Estonian
        "fi-FI",  # Finnish
        "fr-FR",  # French
        "gl-ES",  # Galician
        "de-DE",  # German
        "el-GR",  # Greek
        "he-IL",  # Hebrew
        "hi-IN",  # Hindi
        "hu-HU",  # Hungarian
        "is-IS",  # Icelandic
        "id-ID",  # Indonesian
        "it-IT",  # Italian
        "ja-JP",  # Japanese
        "kn-IN",  # Kannada
        "kk-KZ",  # Kazakh
        "ko-KR",  # Korean
        "lv-LV",  # Latvian
        "lt-LT",  # Lithuanian
        "mk-MK",  # Macedonian
        "ms-MY",  # Malay
        "mr-IN",  # Marathi
        "mi-NZ",  # Maori
        "ne-NP",  # Nepali
        "no-NO",  # Norwegian
        "fa-IR",  # Persian
        "pl-PL",  # Polish
        "pt-PT",  # Portuguese
        "ro-RO",  # Romanian
        "ru-RU",  # Russian
        "sr-RS",  # Serbian
        "sk-SK",  # Slovak
        "sl-SI",  # Slovenian
        "es-ES",  # Spanish
        "sw-KE",  # Swahili
        "sv-SE",  # Swedish
        "fil-PH",  # Tagalog (Filipino)
        "ta-IN",  # Tamil
        "th-TH",  # Thai
        "tr-TR",  # Turkish
        "uk-UA",  # Ukrainian
        "ur-PK",  # Urdu
        "vi-VN",  # Vietnamese
        "cy-GB",  # Welsh
    ]
    # Unused, but required by base class.
    # The models detect the input language automatically.
    _attr_default_language = "en-US"

    # Fallback for endpoints that do not report their own voices and have no
    # stored registry: a single neutral voice id. The layer has no opinion
    # about any vendor's speaker names, and inventing one would be wrong at
    # least as often as offering "Alloy" to a self-hosted engine.
    _supported_voices = [Voice("default", "Default")]

    _supported_formats = ["mp3", "opus", "aac", "flac", "wav", "pcm"]

    _attr_has_entity_name = False

    def __init__(
        self,
        entry: OpenAIConfigEntry,
        subentry: ConfigSubentry,
        voices: list[str] | None = None,
    ) -> None:
        """Initialize the entity."""
        super().__init__(entry, subentry)
        self._attr_name = subentry.title
        # Voices captured at load (or at config time by the flow); None means
        # the endpoint did not answer and we have nothing better than the
        # fallback list.
        self._voices = voices

    def _voice_registry(self) -> list[Voice]:
        """Return the voices to offer: the endpoint's, else OpenAI's list."""
        if self._voices:
            return [Voice(name, name.capitalize()) for name in self._voices]
        return self._supported_voices

    @callback
    @override
    def async_get_supported_voices(self, language: str) -> list[Voice]:
        """Return a list of supported voices for a language."""
        return self._voice_registry()

    @cached_property
    @override
    def default_options(self) -> Mapping[str, Any]:
        """Return a mapping with the default options."""
        return {
            ATTR_VOICE: self._voice_registry()[0].voice_id,
            ATTR_PREFERRED_FORMAT: "mp3",
        }

    def _resolve_format(self, response_format: str | None) -> tuple[str, str]:
        """Return (extension to report, codec to request) for a preferred format.

        ``raw``/``pcm`` is reported as ``wav`` because ffmpeg has no pcm
        input format and a reported pcm extension plays as silence on
        satellites; ``opus`` is reported as ``ogg`` for the same reason.
        """
        if response_format is None:
            response_format = str(self.default_options[ATTR_PREFERRED_FORMAT])
        if response_format in ("ogg", "oga"):
            return "ogg", "opus"
        if response_format == "raw":
            response_format = "pcm"
        if response_format not in self._supported_formats:
            response_format = str(self.default_options[ATTR_PREFERRED_FORMAT])
        return delivery_format(response_format), response_format

    def _speech_kwargs(self, options: Mapping[str, Any], message: str, codec: str) -> dict[str, Any]:
        """Build the speech request arguments from merged options.

        An unset prompt must NOT send ``instructions`` at all: providers
        treat a non-empty instructions field as style control, and
        ``str(None)`` would send the literal word "None" as the instruction.

        Text normalization applies HERE and nowhere else, BEFORE the
        substitutions: prose is what gets rewritten, and notation is only
        ever introduced afterwards. Both rewrites touch only what rides the
        wire to the endpoint — Home Assistant's chat log keeps the original.
        """
        if options.get(CONF_TTS_NORMALIZE_TEXT, DEFAULT_TTS_NORMALIZE_TEXT):
            message = normalize_for_tts(message)
        kwargs = {
            "model": options[CONF_CHAT_MODEL],
            "voice": options[ATTR_VOICE],
            "input": _apply_word_substitutions(
                message, parse_mapping(options.get(CONF_TTS_WORD_SUBSTITUTIONS))
            ),
            "speed": options.get(CONF_TTS_SPEED, RECOMMENDED_TTS_SPEED),
            "response_format": codec,
        }
        prompt = options.get(CONF_PROMPT)
        if prompt:
            kwargs["instructions"] = str(prompt)
        return kwargs

    async def _synthesize(
        self, options: Mapping[str, Any], message: str, codec: str
    ) -> AsyncGenerator[bytes, None]:
        """Request one speech synthesis and yield audio bytes as they arrive.

        ``with_streaming_response`` asks the endpoint for chunked transfer,
        so the first chunk reaches playback while the rest is still being
        synthesised; endpoints that ignore it simply deliver the whole
        response at once. A response that starts with ``{`` is an error body
        that some endpoints return with a 200 status -- refuse it rather
        than poison Home Assistant's TTS cache with JSON bytes.
        """
        client = self.entry.runtime_data
        # Custom request parameters (per-profile) ride in extra_body, exactly
        # like the conversation profile: unset adds no key, a broken template
        # raises before the request goes out. ``voice``/``speed`` are exposed
        # to the templates so one endpoint can tune per speaker.
        speech_kwargs = self._speech_kwargs(options, message, codec)
        extra_body = self._render_request_parameters(
            options,
            {
                "voice": options.get(ATTR_VOICE),
                "speed": options.get(CONF_TTS_SPEED, RECOMMENDED_TTS_SPEED),
            },
        )
        if extra_body:
            speech_kwargs["extra_body"] = extra_body
        # Custom HTTP headers (provider merged with this profile's), same
        # merge rules as every other endpoint. Unset sends no extra_headers.
        if custom_headers := self._custom_headers():
            speech_kwargs["extra_headers"] = custom_headers
        try:
            async with client.audio.speech.with_streaming_response.create(
                **speech_kwargs
            ) as response:
                if response.http_response.status_code != 200:
                    # A real status failure must be named: an opaque error
                    # is how a routing 404 or a concurrency 429 reaches the
                    # user as "JSON body instead of audio" and nothing else.
                    body = await response.http_response.aread()
                    raise HomeAssistantError(
                        f"TTS endpoint returned HTTP {response.http_response.status_code}: "
                        f"{body[:200].decode(errors='replace')}"
                    )
                first = True
                async for chunk in response.iter_bytes():
                    if first:
                        first = False
                        if chunk[:1] == b"{":
                            raise HomeAssistantError(
                                "TTS endpoint returned a JSON body instead of audio"
                            )
                    yield chunk
        except OpenAIError as exc:
            _LOGGER.exception("Error during TTS")
            raise HomeAssistantError(exc) from exc

    @override
    async def async_get_tts_audio(
        self, message: str, language: str, options: dict[str, Any]
    ) -> TtsAudioType:
        """Load tts audio file from the engine."""

        merged = {**self.default_options, **self.subentry.data, **options}
        _response_format, codec = self._resolve_format(merged.get(ATTR_PREFERRED_FORMAT))
        data = bytearray()
        async for chunk in self._synthesize(merged, message, codec):
            data.extend(chunk)
        # Ask for a format; trust the bytes. Home Assistant reads the
        # extension we return as a promise about them, and an endpoint that
        # cannot encode what we asked answers with something else.
        actual = sniff_audio(bytes(data))
        if actual is not None:
            return actual, bytes(data)
        # Bare PCM: report wav, with a header carrying the real size.
        data = bytearray(wav_header(data_size=len(data))) + data
        return delivery_format("pcm"), bytes(data)

    @override
    async def async_stream_tts_audio(self, request: TTSAudioRequest) -> TTSAudioResponse:
        """Generate speech from an incoming message stream.

        Two switches decide the shape, both per profile:

        - ``tts_stream_audio``: yield chunks as the endpoint produces them
          instead of waiting for the whole clip. Off sends the request down
          the classic single-fetch path -- the escape hatch for endpoints
          that mangle chunked HTTP.
        - ``tts_stream_sentences``: synthesise sentence by sentence from the
          arriving text so playback of the first sentence overlaps with the
          agent still composing the rest. Only pcm and mp3 responses can be
          joined cleanly; other formats collapse to one request. When the
          text turns out to be complete up front (a plain speak call), the
          pipeline collapses to exactly one request too.

        Overriding this method is also what tells Home Assistant the entity
        accepts streaming input.
        """
        merged = {**self.default_options, **self.subentry.data, **request.options}
        _response_format, codec = self._resolve_format(merged.get(ATTR_PREFERRED_FORMAT))

        if not merged.get(CONF_TTS_STREAM_AUDIO, DEFAULT_TTS_STREAM_AUDIO) or codec not in (
            "pcm",
            "mp3",
        ):
            # Atomic path, mirroring core's default wrapper: drain the text,
            # fetch once, yield the whole clip. wav and friends stay here
            # because a streamed header would claim a length nobody knows.
            message = "".join([chunk async for chunk in request.message_gen])
            extension, data = await self.async_get_tts_audio(
                message, request.language, request.options
            )
            if extension is None or data is None:
                raise HomeAssistantError(
                    f"TTS engine {self.entity_id} returned no audio"
                )

            async def _one_shot() -> AsyncGenerator[bytes, None]:
                yield data

            return TTSAudioResponse(extension=extension, data_gen=_one_shot())

        async def synthesize(text: str) -> AsyncGenerator[bytes, None]:
            async for chunk in self._synthesize(merged, text, codec):
                yield chunk

        if merged.get(CONF_TTS_STREAM_SENTENCES, DEFAULT_TTS_STREAM_SENTENCES):
            data_gen: AsyncGenerator[bytes, None] = pipelined_audio_stream(
                request.message_gen,
                synthesize,
                codec,
                lambda coro, name: self.hass.async_create_task(coro, name),
            )
        else:
            message = "".join([chunk async for chunk in request.message_gen])
            data_gen = synthesize(message)

        # Ask for a format; trust the bytes. The extension we hand Home
        # Assistant is a promise about them, and an endpoint that cannot
        # encode what we asked answers with something else — so the first
        # chunk decides. Reading it here costs the first-byte latency we
        # would pay anyway when the consumer starts pulling.
        first = await anext(data_gen, None)
        if first is None:
            # A stream that produced no audio: nothing to sniff. Keep the
            # requested delivery and let Home Assistant see an empty clip.
            return TTSAudioResponse(extension=delivery_format(codec), data_gen=data_gen)

        async def _with_first() -> AsyncGenerator[bytes, None]:
            yield first
            async for chunk in data_gen:
                yield chunk

        actual = sniff_audio(first)
        if actual is not None:
            return TTSAudioResponse(extension=actual, data_gen=_with_first())
        # Bare PCM: HA's ffmpeg has no pcm input format, so ship a
        # streaming WAV wrapper (unknown length, filled by the reader).
        return TTSAudioResponse(
            extension=delivery_format("pcm"), data_gen=pcm_as_wav(_with_first())
        )
