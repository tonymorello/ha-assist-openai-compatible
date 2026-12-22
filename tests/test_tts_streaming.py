"""The sentence pipeline splits, joins, and collapses correctly.

The pipeline is the latency-critical path of streaming TTS: it must start
synthesis on the first sentence while text is still arriving, join the
audio pieces into one stream a decoder reads to the end, and collapse to
exactly one request when the text was complete up front (a plain speak
call must not fragment).
"""

import asyncio

import pytest

from custom_components.ha_assist_openai_compatible.pcm_wav import pcm_as_wav, wav_header
from custom_components.ha_assist_openai_compatible.tts_streaming import (
    _strip_mp3_metadata,
    pipelined_audio_stream,
)


def _create_task(coro, name):  # noqa: ANN001 -- test scheduler
    return asyncio.create_task(coro, name=name)


async def _gen(chunks: list[str], delay: float = 0.0):
    for chunk in chunks:
        if delay:
            await asyncio.sleep(delay)
        yield chunk


async def _collect(agen) -> bytes:  # noqa: ANN001
    return b"".join([chunk async for chunk in agen])


async def test_complete_text_collapses_to_one_request() -> None:
    """Text that arrived whole must produce exactly one un-split request."""
    calls: list[str] = []

    async def synthesize(text: str):
        calls.append(text)
        yield b"A" * 10

    stats: dict = {}
    audio = await _collect(
        pipelined_audio_stream(
            _gen(["Hello there. How are you doing today?"]),
            synthesize,
            "pcm",
            _create_task,
            stats,
        )
    )
    assert calls == ["Hello there. How are you doing today?"]
    assert audio == b"A" * 10
    assert stats == {"requests": 1, "single_request": True}


async def test_first_sentence_goes_alone_and_early() -> None:
    """A slow text stream must trigger a request before the rest arrives."""
    calls: list[str] = []
    done_first = asyncio.Event()

    async def synthesize(text: str):
        calls.append(text)
        if len(calls) == 1:
            done_first.set()
        yield text.encode()

    # The second sentence only appears after 0.3 s; the first request must
    # not wait for it.
    text_gen = _gen(["First sentence. ", "Second sentence. ", "Third."], delay=0.3)
    audio = await _collect(
        pipelined_audio_stream(text_gen, synthesize, "pcm", _create_task)
    )
    assert calls[0] == "First sentence."
    assert b"First sentence." in audio
    assert b"Second sentence." in audio
    assert len(calls) >= 2


async def test_pcm_pieces_concatenate_in_order() -> None:
    """PCM has no header, so joined pieces are the requests' bytes in order.

    The schedule is (1, 3): the first sentence alone, then batches --
    exactly what Nabu Casa and ElevenLabs settled on.
    """
    calls: list[str] = []

    async def synthesize(text: str):
        calls.append(text)
        yield b"[" + text.encode() + b"]"

    audio = await _collect(
        pipelined_audio_stream(
            _gen(["Alpha one. ", "Alpha two. ", "Beta."], delay=0.2),
            synthesize,
            "pcm",
            _create_task,
        )
    )
    assert audio == b"[Alpha one.][Alpha two. Beta.]"
    assert len(calls) == 2


async def test_mp3_metadata_is_stripped_from_joined_pieces() -> None:
    """An ID3v2 tag mid-stream would break decoding; it must be removed."""
    id3 = b"ID3\x03\x00\x00\x00\x00\x00\x0A" + b"t" * 10
    frame = bytes([0xFF, 0xFB, 0x90, 0x00])  # MPEG1 L3 128k sync header

    async def synthesize(text: str):
        if text.startswith("One"):
            yield frame + b"audio1"
        else:
            yield id3 + frame + b"audio2"

    audio = await _collect(
        pipelined_audio_stream(
            _gen(["One. ", "Two. ", "Three."], delay=0.2),
            synthesize,
            "mp3",
            _create_task,
        )
    )
    assert audio.count(frame) == 2
    assert audio.count(b"ID3") == 0  # only the first piece survives header-free


def test_strip_mp3_handles_plain_frames() -> None:
    """OpenAI-style responses (bare frames) pass through untouched."""
    data = bytes([0xFF, 0xFB, 0x90, 0x00]) + b"payload"
    assert _strip_mp3_metadata(data) == data


async def test_unpipelineable_format_is_rejected() -> None:
    async def synthesize(text: str):
        yield b""

    with pytest.raises(ValueError, match="cannot be pipelined"):
        await _collect(pipelined_audio_stream(_gen(["x"]), synthesize, "aac", _create_task))


async def test_text_stream_error_is_reported_to_the_consumer() -> None:
    async def bad_gen():
        yield "Fine. "
        raise RuntimeError("agent died")

    async def synthesize(text: str):
        yield b""

    with pytest.raises(RuntimeError, match="agent died"):
        await _collect(pipelined_audio_stream(bad_gen(), synthesize, "pcm", _create_task))


# --- pcm_wav ------------------------------------------------------------------


async def test_pcm_as_wav_wraps_chunks_in_an_unknown_length_header() -> None:
    audio = await _collect(pcm_as_wav(_async_bytes([b"\x01\x02", b"\x03\x04"])))
    assert audio[:4] == b"RIFF"
    assert audio[36:40] == b"data"
    # Unknown length sentinel: strict readers take it as "read to EOF".
    assert audio[40:44] == b"\xff\xff\xff\xff"
    assert audio[44:] == b"\x01\x02\x03\x04"


async def test_pcm_as_wav_sends_no_header_when_the_stream_fails_first() -> None:
    async def failing():
        raise RuntimeError("no audio")
        yield b""  # pragma: no cover

    collected = bytearray()
    with pytest.raises(RuntimeError):
        async for chunk in pcm_as_wav(failing()):
            collected.extend(chunk)
    assert bytes(collected) == b""


def test_wav_header_with_known_size_states_the_size() -> None:
    header = wav_header(data_size=1000)
    assert header[4:8] == (36 + 1000).to_bytes(4, "little")
    assert header[40:44] == (1000).to_bytes(4, "little")


async def _async_bytes(chunks: list[bytes]):
    for chunk in chunks:
        yield chunk
