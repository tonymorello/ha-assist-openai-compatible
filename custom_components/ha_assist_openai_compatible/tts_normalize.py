"""Rewrite markdown-heavy text into plain sentences for speech.

Language models answer in markdown; speech models read it verbatim, so a
bullet list becomes "dash milk dash eggs" and a table becomes a storm of
pipes. This module turns structure into prose — headings lose their hashes,
lists become sentences, table rows read as ``label: value`` — and drops
emoji, which no speech model can say.

The rewrite applies only to what rides the wire to the endpoint; the Home
Assistant chat log keeps the original text. It runs BEFORE pronunciation
substitutions, so notation configured by the user is never a rewrite target.
"""

from __future__ import annotations

import re

# Emoji and pictographic symbols, including the glue that joins them:
# zero-width joiner, variation selectors, keycap combining marks. Arrows
# and geometric shapes are included on purpose — an LLM's "20 → 68" reads
# as "twenty rightwards arrow sixty-eight" otherwise.
_EMOJI_CLASS = (
    "[\U0001F000-\U0001FAFF"  # pictographs, emoticons, transport, flags
    "\U0001FB00-\U0001FBFF"  # faces and gestures extended-B
    "\U00002190-\U000021FF"  # arrows
    "\U00002300-\U000023FF"  # misc technical (⏰ ⏳ ⏩)
    "\U00002600-\U000027BF"  # misc symbols and dingbats (✅ ❌ ❤ ⚠ ✨)
    "\U00002B00-\U00002BFF"  # arrows and geometric (⬅ ⬛ ⭐ ⭕)
    "\U0000FE00-\U0000FE0F"  # variation selectors
    "\U0000200D"  # zero-width joiner
    "\U000020E3"  # combining enclosing keycap
    "]"
)
_EMOJI_RE = re.compile(_EMOJI_CLASS)

# Cheap guard for the common case: text with none of these shapes is
# returned untouched, byte for byte.
_SUSPECT_RE = re.compile(
    _EMOJI_CLASS
    + r"|^\s*(```|#{1,6}\s|[-*+]\s|\d+[.)]\s|>|\[[ xX]\])"
    r"|\|.*\|"
    r"|!\[[^\]]*\]\([^)]*\)|\[[^\]]+\]\([^)]*\)"
    r"|[*_~]\S",
    re.MULTILINE,
)

_FENCE_RE = re.compile(r"^\s*```")
_HEADING_RE = re.compile(r"^\s*#{1,6}\s+")
_QUOTE_RE = re.compile(r"^\s*>+\s?")
_HRULE_RE = re.compile(r"^\s*([-*_])(?:\s*\1){2,}\s*$")
_CHECKBOX_RE = re.compile(r"^\s*[-*+]\s+\[[ xX]\]\s+(.+)$")
_BULLET_RE = re.compile(r"^\s*[-*+]\s+(.+)$")
_ORDERED_RE = re.compile(r"^\s*\d+[.)]\s+(.+)$")
_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)+\|?\s*$")

_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
_LINK_RE = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_CODE_SPAN_RE = re.compile(r"`([^`]*)`")


def _inline(text: str) -> str:
    """Strip inline markdown decoration and emoji from one text run."""
    text = _IMAGE_RE.sub(lambda m: m.group(1), text)
    text = _LINK_RE.sub(lambda m: m.group(1), text)
    text = _CODE_SPAN_RE.sub(lambda m: m.group(1), text)
    text = text.replace("~~", "")
    # Lone emphasis markers are dropped, but a marker flanked by the
    # characters that make it meaningful prose is kept: ``foo_bar_baz``
    # keeps its underscores (both neighbours alphanumeric), ``2*3`` keeps
    # its asterisk (both neighbours digits).
    text = re.sub(
        r"\*",
        lambda m: _keep_if_between(m, str.isdigit),
        text,
    )
    text = re.sub(
        r"_",
        lambda m: _keep_if_between(m, str.isalnum),
        text,
    )
    text = _EMOJI_RE.sub("", text)
    return re.sub(r"[ \t]+", " ", text).strip()


def _keep_if_between(match: re.Match[str], allowed) -> str:
    """Return the matched marker only if both neighbours satisfy ``allowed``."""
    string, index = match.string, match.start()
    prev = string[index - 1] if index > 0 else ""
    nxt = string[index + 1] if index + 1 < len(string) else ""
    return match.group(0) if prev and nxt and allowed(prev) and allowed(nxt) else ""


def _cells(line: str) -> list[str]:
    """Split a table row into stripped, inline-normalized cell values."""
    stripped = line.strip().strip("|")
    return [_inline(cell) for cell in stripped.split("|")]


def _table_to_prose(rows: list[str]) -> list[str]:
    """Render buffered table lines as sentences.

    A second line matching the separator pattern marks the first row as a
    header, and every data row then reads ``label: value`` pairs — the way
    a person dictating a table would. Without a header the cells are simply
    joined, which is the least wrong thing to say about them.
    """
    if len(rows) >= 2 and _TABLE_SEP_RE.match(rows[1]):
        header = [c for c in _cells(rows[0]) if c]
        body = rows[2:]
    else:
        header = []
        body = rows
    sentences: list[str] = []
    for row in body:
        cells = [c for c in _cells(row) if c]
        if not cells:
            continue
        if len(header) == 2 and len(cells) == 2:
            # The overwhelmingly common shape — a name column and a value
            # column — reads as people dictate it: "Temperature: 22", not
            # "Sensor: Temperature, Value: 22".
            sentences.append(_sentence(f"{cells[0]}: {cells[1]}"))
        elif header:
            parts = []
            for index, value in enumerate(cells):
                if index < len(header):
                    parts.append(f"{header[index]}: {value}")
                else:
                    parts.append(value)
            sentences.append(_sentence(", ".join(parts)))
        else:
            sentences.append(_sentence(", ".join(cells)))
    return sentences


def _sentence(text: str) -> str:
    """Close a constructed sentence with a period unless it already ends."""
    if text and text[-1] not in ".!?;:":
        return text + "."
    return text


def _join_list(items: list[str]) -> str:
    """Collapse a list run into one spoken sentence.

    Items that are themselves sentences are joined with spaces; bare items
    become a comma-separated series, which reads as a list the way a human
    would say it.
    """
    if not items:
        return ""
    joined = ""
    for item in items:
        if not joined:
            joined = item
        elif joined[-1] in ".!?":
            joined += " " + item
        else:
            joined += ", " + item
    return _sentence(joined)


def normalize_for_tts(text: str) -> str:
    """Rewrite markdown and emoji into plain prose for a speech endpoint.

    Structural rules: fenced code keeps its content and loses the fences;
    headings, quotes and rules lose their markers (rules disappear); bullet,
    numbered and checkbox lists become sentences; tables become prose rows.
    Plain prose passes through unchanged.
    """
    if not text or not _SUSPECT_RE.search(text):
        return text

    lines = text.splitlines()
    out: list[str] = []
    list_run: list[str] = []
    table_run: list[str] = []
    in_fence = False

    def flush_list() -> None:
        if list_run:
            out.append(_join_list(list_run))
            list_run.clear()

    def flush_table() -> None:
        if table_run:
            out.extend(_table_to_prose(table_run))
            table_run.clear()

    for line in lines:
        if _FENCE_RE.match(line):
            in_fence = not in_fence
            continue
        if in_fence:
            # Code inside a fence is read as text: better a literal
            # reading than silence.
            stripped = line.strip()
            if stripped:
                flush_list()
                flush_table()
                out.append(_inline(stripped))
            continue
        if "|" in line:
            flush_list()
            table_run.append(line)
            continue
        if _TABLE_SEP_RE.match(line):
            # A separator without accumulated rows is not a table.
            flush_list()
            continue
        flush_table()
        if _HRULE_RE.match(line):
            flush_list()
            continue
        checkbox = _CHECKBOX_RE.match(line)
        bullet = _BULLET_RE.match(line) if checkbox is None else None
        ordered = _ORDERED_RE.match(line) if checkbox is None and bullet is None else None
        if checkbox or bullet or ordered:
            item = _inline((checkbox or bullet or ordered).group(1))
            if item:
                list_run.append(item)
            continue
        flush_list()
        content = _QUOTE_RE.sub("", line)
        content = _HEADING_RE.sub("", content)
        content = _inline(content)
        if content:
            out.append(content)

    flush_list()
    flush_table()

    # Blank lines survive as pauses; runs of them collapse to one.
    result: list[str] = []
    blank = False
    for line in out:
        if not line:
            if not blank and result:
                result.append("")
            blank = True
            continue
        result.append(line)
        blank = False
    return "\n".join(result).strip()
