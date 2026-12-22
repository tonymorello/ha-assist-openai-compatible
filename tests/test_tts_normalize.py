"""Speech-text normalization: markdown and emoji become plain prose.

Two layers are guarded here: the pure rewriter in ``tts_normalize``, and
its wiring in ``_speech_kwargs`` — the toggle default, the opt-out, and
the ordering (normalization first, user substitutions last).
"""

from homeassistant.components.tts import ATTR_VOICE

from custom_components.ha_assist_openai_compatible.const import (
    CONF_CHAT_MODEL,
    CONF_TTS_NORMALIZE_TEXT,
    CONF_TTS_WORD_SUBSTITUTIONS,
)
from custom_components.ha_assist_openai_compatible.tts import OpenAITTSEntity
from custom_components.ha_assist_openai_compatible.tts_normalize import (
    normalize_for_tts,
)

# -- the rewriter ----------------------------------------------------------


def test_plain_prose_is_untouched() -> None:
    text = "The kitchen lights are on and the temperature is 21 degrees."
    assert normalize_for_tts(text) == text


def test_headings_and_emphasis_lose_their_markers() -> None:
    text = "## Summary\nThe **boiler** is *fine* and the `pump` too."
    assert normalize_for_tts(text) == "Summary\nThe boiler is fine and the pump too."


def test_snake_case_and_multiplication_keep_their_marks() -> None:
    text = "Use entity_id foo_bar_baz and compute 2*3."
    assert normalize_for_tts(text) == "Use entity_id foo_bar_baz and compute 2*3."


def test_bullets_become_a_sentence() -> None:
    text = "Buy:\n- 🥕 milk\n- eggs\n- ⚠️ check the boiler"
    assert normalize_for_tts(text) == "Buy:\nmilk, eggs, check the boiler."


def test_numbered_lists_lose_their_counts() -> None:
    text = "1. Turn on the lights.\n2. Lock the door.\n3. Set the alarm"
    assert normalize_for_tts(text) == "Turn on the lights. Lock the door. Set the alarm."


def test_checkboxes_are_dropped() -> None:
    text = "- [ ] milk\n- [x] eggs"
    assert normalize_for_tts(text) == "milk, eggs."


def test_table_rows_read_as_label_and_value() -> None:
    text = (
        "| Sensor | Value |\n"
        "|---|:---|\n"
        "| Temperature | 22°C 🌡️ |\n"
        "| Humidity | 40% |"
    )
    assert normalize_for_tts(text) == (
        "Temperature: 22°C.\nHumidity: 40%."
    )


def test_table_without_a_header_row_is_just_joined() -> None:
    # No separator line marks the first row: cells are joined, no invented
    # labels.
    text = "| a | b |\n| c | d |"
    assert normalize_for_tts(text) == "a, b.\nc, d."


def test_wide_tables_pair_cells_with_their_headers() -> None:
    text = "| Room | Temp | State |\n|---|---|---|\n| Kitchen | 22 | ok |"
    assert normalize_for_tts(text) == "Room: Kitchen, Temp: 22, State: ok."


def test_links_keep_the_anchor_images_keep_their_alt() -> None:
    text = "See [the manual](https://example.com/m.pdf) ![diagram](img.png)"
    assert normalize_for_tts(text) == "See the manual diagram"


def test_emoji_arrows_flags_and_joiners_are_dropped() -> None:
    text = "Done ✅ ❤️ family 👨‍👩‍👧 flag 🇺🇸 keycap 1️⃣ 20 → 68 degrees"
    assert normalize_for_tts(text) == "Done family flag keycap 1 20 68 degrees"


def test_quotes_rules_and_fences_lose_their_syntax() -> None:
    text = "> Quoted advice\n\n---\n\n```python\nprint('hello')\n```"
    assert normalize_for_tts(text) == "Quoted advice\nprint('hello')"


def test_normalization_is_idempotent() -> None:
    text = "## Plan\n- milk\n- 🥕 eggs\n\n| A | B |\n|-|-|\n| 1 | 2 |"
    once = normalize_for_tts(text)
    assert normalize_for_tts(once) == once


# -- the wiring ------------------------------------------------------------


def _kwargs(options: dict, message: str) -> dict:
    return OpenAITTSEntity._speech_kwargs(None, options, message, "wav")  # type: ignore[arg-type]


def _base() -> dict:
    return {CONF_CHAT_MODEL: "m", ATTR_VOICE: "v"}


def test_normalization_is_on_by_default() -> None:
    kwargs = _kwargs(_base(), "- milk\n- eggs 🎉")
    assert kwargs["input"] == "milk, eggs."


def test_opt_out_sends_the_text_verbatim() -> None:
    raw = "- milk\n- eggs 🎉"
    kwargs = _kwargs({**_base(), CONF_TTS_NORMALIZE_TEXT: False}, raw)
    assert kwargs["input"] == raw


def test_substitutions_apply_after_normalization() -> None:
    # The word survives the rewrite as prose, then the user's notation
    # replaces it — the proof of the ordering.
    options = {
        **_base(),
        CONF_TTS_WORD_SUBSTITUTIONS: "Nevaeh: '[N EH V AH1]'",
    }
    kwargs = _kwargs(options, "- Nevaeh is 🎉 here")
    assert kwargs["input"] == "[N EH V AH1] is here."
