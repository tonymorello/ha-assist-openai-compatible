"""Speech to text support for an OpenAI-shaped endpoint."""

from collections.abc import AsyncIterable
import io
import logging
from typing import TYPE_CHECKING, Any, override
import wave

from openai import OpenAIError

from homeassistant.components import stt
from homeassistant.const import CONF_PROMPT
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers.chat_session import current_session
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from .const import CONF_CHAT_MODEL, CONF_REQUEST_PARAMETERS, DEFAULT_STT_PROMPT
from .entity import OpenAIBaseLLMEntity

if TYPE_CHECKING:
    from . import OpenAIConfigEntry

_LOGGER = logging.getLogger(__name__)

PARALLEL_UPDATES = 0

# Attribute names Home Assistant owns. An endpoint field with one of these
# names would shadow the entity's own API, so it is dropped; every other
# field is published under the name the endpoint chose.
_RESERVED_ATTRS = frozenset(
    {
        "attribution",
        "device_class",
        "entity_id",
        "friendly_name",
        "icon",
        "supported_features",
        "unit_of_measurement",
    }
)


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: OpenAIConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up STT entities."""
    for subentry in config_entry.subentries.values():
        if subentry.subentry_type != "stt":
            continue

        async_add_entities(
            [OpenAISTTEntity(config_entry, subentry)],
            config_subentry_id=subentry.subentry_id,
        )


class OpenAISTTEntity(stt.SpeechToTextEntity, OpenAIBaseLLMEntity):
    """OpenAI Speech to text entity."""

    def __init__(self, config_entry, subentry) -> None:
        """Init the entity."""
        super().__init__(config_entry, subentry)
        # The endpoint's full response body: the declared ``text`` plus any
        # undeclared fields the endpoint emits (the OpenAI SDK keeps those on
        # model_extra). Publishing what the endpoint returned is the user's
        # configuration choice — we neither invent nor filter field names.
        self._last_response: dict[str, Any] = {}

    @property
    @override
    def extra_state_attributes(self) -> dict[str, Any]:
        """The endpoint's last response body, fields at attribute root.

        The contract is one sentence: attributes are the endpoint's response,
        verbatim. A stock endpoint yields just its text; anything extra an
        endpoint emits (speaker, confidence, timing, segments) reaches
        templates and automators under the name the endpoint chose, with no
        adapter code in between. Names that Home Assistant owns are not
        shadowed by endpoint fields — they are dropped with a debug log.
        """
        attrs: dict[str, Any] = {}
        for key, value in self._last_response.items():
            if key in _RESERVED_ATTRS:
                _LOGGER.debug(
                    "Ignoring endpoint field %r on %s: reserved by Home Assistant",
                    key,
                    self.entity_id,
                )
                continue
            attrs[key] = value
        return attrs

    @property
    @override
    def supported_languages(self) -> list[str]:
        """Return a list of supported languages."""
        # https://developers.openai.com/api/docs/guides/speech-to-text#supported-languages
        # The model may also transcribe the audio in other
        # languages but with lower quality
        return [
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

    @property
    @override
    def supported_formats(self) -> list[stt.AudioFormats]:
        """Return a list of supported formats."""
        # https://developers.openai.com/api/docs/guides/speech-to-text#transcriptions
        # Safe to advertise OGG: Wisp's adapter converts whatever arrives
        # before the speakerd side-channel, so speaker identity survives any
        # negotiated format.
        return [stt.AudioFormats.WAV, stt.AudioFormats.OGG]

    @property
    @override
    def supported_codecs(self) -> list[stt.AudioCodecs]:
        """Return a list of supported codecs."""
        return [stt.AudioCodecs.PCM, stt.AudioCodecs.OPUS]

    @property
    @override
    def supported_bit_rates(self) -> list[stt.AudioBitRates]:
        """Return a list of supported bit rates."""
        return [
            stt.AudioBitRates.BITRATE_8,
            stt.AudioBitRates.BITRATE_16,
            stt.AudioBitRates.BITRATE_24,
            stt.AudioBitRates.BITRATE_32,
        ]

    @property
    @override
    def supported_sample_rates(self) -> list[stt.AudioSampleRates]:
        """Return a list of supported sample rates."""
        return [
            stt.AudioSampleRates.SAMPLERATE_8000,
            stt.AudioSampleRates.SAMPLERATE_11000,
            stt.AudioSampleRates.SAMPLERATE_16000,
            stt.AudioSampleRates.SAMPLERATE_18900,
            stt.AudioSampleRates.SAMPLERATE_22000,
            stt.AudioSampleRates.SAMPLERATE_32000,
            stt.AudioSampleRates.SAMPLERATE_37800,
            stt.AudioSampleRates.SAMPLERATE_44100,
            stt.AudioSampleRates.SAMPLERATE_48000,
        ]

    @property
    @override
    def supported_channels(self) -> list[stt.AudioChannels]:
        """Return a list of supported channels."""
        return [stt.AudioChannels.CHANNEL_MONO, stt.AudioChannels.CHANNEL_STEREO]

    @override
    async def async_process_audio_stream(
        self, metadata: stt.SpeechMetadata, stream: AsyncIterable[bytes]
    ) -> stt.SpeechResult:
        """Process an audio stream to STT service."""
        audio_bytes = bytearray()
        async for chunk in stream:
            audio_bytes.extend(chunk)
        audio_data = bytes(audio_bytes)
        if metadata.format == stt.AudioFormats.WAV:
            # Add missing wav header
            wav_buffer = io.BytesIO()

            with wave.open(wav_buffer, "wb") as wf:
                wf.setnchannels(metadata.channel.value)
                wf.setsampwidth(metadata.bit_rate.value // 8)
                wf.setframerate(metadata.sample_rate.value)
                wf.writeframes(audio_data)

            audio_data = wav_buffer.getvalue()

        options = self.subentry.data
        client = self.entry.runtime_data

        # Session correlation: the assist pipeline runs inside HA's
        # chat_session context, so the current conversation id identifies the
        # source of this utterance. Send it both as a header (gateways
        # rewrite client headers; the audio adapter accepts the variants) and
        # as a form field (survives request re-serialization) — the adapter
        # scopes its best-speaker ratchet to it, so a weaker later take can
        # never downgrade the attribution the prompt reads. Outside a chat
        # session (plain API calls) nothing is sent and the adapter keeps its
        # unscoped bucket.
        kwargs: dict[str, Any] = {}
        body: dict[str, Any] = {}
        # Profile request parameters (YAML mapping, same contract as the
        # conversation and TTS profiles): merged into the transcription body
        # via extra_body, so attribution-aware audio endpoints can receive
        # e.g. `text_mode: annotated`. Integration-managed fields below win
        # over stored ones of the same name. A broken template logs and sends
        # without the parameters rather than failing the utterance.
        try:
            body.update(self._render_request_parameters(options))
        except HomeAssistantError:
            _LOGGER.exception("Error rendering STT request parameters")
        session = current_session.get()
        # Custom HTTP headers (provider merged with this profile's), same
        # merge rules as every other endpoint. The session id below is
        # integration-managed: an explicitly configured header of that name
        # wins over it, otherwise the feature fills it.
        custom_headers = self._custom_headers(
            session.conversation_id if session else None
        )
        if session:
            custom_headers.setdefault("x-session-id", session.conversation_id)
            body["session_id"] = session.conversation_id
            # Speaker pin: when the session has an authenticated owner
            # (phone/browser logged in as a user), send their username.
            # The audio adapter pins the speaker to it regardless of the
            # voice match — a login is stronger evidence of identity than
            # a voiceprint. Voice-satellite runs act for no user, so
            # nothing is sent there and the adapter keeps its leader logic.
            if isinstance(owner := session.user_id, str) and (
                user := await self.hass.auth.async_get_user(owner)
            ) is not None:
                # Field "username", not "user": user is a reserved
                # OpenAI transcription parameter and gateways consume it.
                body["username"] = user.name or owner
        if body:
            kwargs["extra_body"] = body
        if custom_headers:
            kwargs["extra_headers"] = custom_headers

        try:
            response = await client.audio.transcriptions.create(
                model=options[CONF_CHAT_MODEL],
                file=(f"a.{metadata.format.value}", audio_data),
                response_format="json",
                language=metadata.language.split("-")[0],
                prompt=options.get(CONF_PROMPT, DEFAULT_STT_PROMPT),
                **kwargs,
            )
        except OpenAIError:
            _LOGGER.exception("Error during STT")
        else:
            if response.text:
                # The endpoint's full body: declared text plus whatever
                # undeclared fields it emitted (kept on model_extra by the
                # SDK). We merge verbatim — no field names hardcoded here;
                # what the endpoint outputs is the user's configuration.
                self._last_response = {
                    "text": response.text,
                    **(response.model_extra or {}),
                }
                # Core's internal_async_process_audio_stream_with_progress
                # writes our state BEFORE calling this method, so the state
                # machine otherwise always shows the PREVIOUS utterance's
                # attributes. Re-write after setting them so the current
                # speaker/text are visible to templates and the dashboard.
                self.async_write_ha_state()
                return stt.SpeechResult(
                    response.text,
                    stt.SpeechResultState.SUCCESS,
                )

        return stt.SpeechResult(None, stt.SpeechResultState.ERROR)
