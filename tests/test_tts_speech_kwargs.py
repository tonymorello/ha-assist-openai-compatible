"""An unset TTS prompt must send NO instructions field.

Regression: the builder used ``str(options.get(CONF_PROMPT))``, so an unset
prompt sent the literal word "None" — style-capable providers switch to
instruct mode on any non-empty instructions, producing styled speech nobody
asked for. An empty prompt must be indistinguishable from no prompt at all.
"""

from homeassistant.components.tts import ATTR_VOICE

from custom_components.ha_assist_openai_compatible.const import (
    CONF_CHAT_MODEL,
    CONF_PROMPT,
    CONF_TTS_SPEED,
)
from custom_components.ha_assist_openai_compatible.tts import OpenAITTSEntity


def _kwargs(options: dict, message: str = "hello") -> dict:
    """Build speech args without instantiating the entity (the method
    reads only its arguments)."""
    return OpenAITTSEntity._speech_kwargs(None, options, message, "wav")  # type: ignore[arg-type]


def test_unset_prompt_omits_instructions() -> None:
    kwargs = _kwargs({CONF_CHAT_MODEL: "cosyvoice3-clone", ATTR_VOICE: "janet"})
    assert "instructions" not in kwargs
    assert kwargs["input"] == "hello"


def test_empty_prompt_omits_instructions() -> None:
    kwargs = _kwargs(
        {CONF_CHAT_MODEL: "cosyvoice3-clone", ATTR_VOICE: "janet", CONF_PROMPT: ""}
    )
    assert "instructions" not in kwargs


def test_set_prompt_is_sent_verbatim() -> None:
    prompt = "Please say a sentence as loudly as possible."
    kwargs = _kwargs(
        {CONF_CHAT_MODEL: "cosyvoice3-clone", ATTR_VOICE: "janet", CONF_PROMPT: prompt}
    )
    assert kwargs["instructions"] == prompt


def test_speed_still_sent() -> None:
    kwargs = _kwargs({CONF_CHAT_MODEL: "m", ATTR_VOICE: "v", CONF_TTS_SPEED: 1.25})
    assert kwargs["speed"] == 1.25
