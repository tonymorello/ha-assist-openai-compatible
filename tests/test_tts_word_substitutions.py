"""Word substitutions ride on the wire only, with strict matching rules.

The stored option is YAML text, parsed by the same grammar as the other
free-form fields. Matching is case-insensitive and whole-word; bracketed
notation in the text is never touched; replacements are never rescanned;
longer keys win over shorter ones that would match inside them.
"""

from homeassistant.components.tts import ATTR_VOICE

from custom_components.ha_assist_openai_compatible.const import (
    CONF_CHAT_MODEL,
    CONF_TTS_WORD_SUBSTITUTIONS,
)
from custom_components.ha_assist_openai_compatible.tts import OpenAITTSEntity

BASE = {CONF_CHAT_MODEL: "cosyvoice3-clone", ATTR_VOICE: "janet"}

NEVAEH = "[N AH0 V EY1 AH0]"


def _input(options: dict, message: str) -> str:
    """Build speech args without instantiating the entity (the method
    reads only its arguments)."""
    return OpenAITTSEntity._speech_kwargs(None, options, message, "wav")["input"]  # type: ignore[arg-type]


def _with(subs: str) -> dict:
    return {**BASE, CONF_TTS_WORD_SUBSTITUTIONS: subs}


def test_unset_leaves_text_verbatim() -> None:
    assert _input(BASE, "plain text") == "plain text"


def test_empty_mapping_leaves_text_verbatim() -> None:
    assert _input(_with(""), "plain text") == "plain text"


def test_case_insensitive_whole_word() -> None:
    options = _with(f"Nevaeh: '{NEVAEH}'")
    assert (
        _input(options, "Ask Nevaeh and nevaeh please")
        == f"Ask {NEVAEH} and {NEVAEH} please"
    )


def test_quoted_and_unquoted_values_agree() -> None:
    """An unquoted bracket value parses as a YAML flow sequence; both
    spellings must reach the endpoint as the same bracket notation."""
    quoted = _input(_with(f"Nevaeh: '{NEVAEH}'"), "Nevaeh")
    unquoted = _input(_with(f"Nevaeh: {NEVAEH}"), "Nevaeh")
    assert quoted == unquoted == NEVAEH


def test_existing_bracketed_span_untouched() -> None:
    options = _with(f"AH0: nope\nNevaeh: '{NEVAEH}'")
    assert _input(options, f"{NEVAEH} stays verbatim") == f"{NEVAEH} stays verbatim"


def test_replacement_is_not_rescanned() -> None:
    """The inserted notation contains AH0; a second key for AH0 must not
    fire inside it."""
    options = _with(f"Nevaeh: {NEVAEH}\nAH0: nope")
    assert _input(options, "Nevaeh") == NEVAEH


def test_longest_key_wins_for_phrase_keys() -> None:
    options = _with("'hot dog': phrase\ndog: solo")
    assert _input(options, "a hot dog day") == "a phrase day"


def test_no_partial_word_match() -> None:
    options = _with("apple: X")
    assert _input(options, "pineapple and apple") == f"pineapple and X"


def test_multiple_keys_applied_in_one_pass() -> None:
    options = _with(f"Nevaeh: '{NEVAEH}'\nAlex: '[AE1 L K S]'")
    assert (
        _input(options, "Nevaeh and alex")
        == f"{NEVAEH} and [AE1 L K S]"
    )
