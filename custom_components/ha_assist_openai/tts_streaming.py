"""Sentence-level pipelining for streaming TTS.

Adapted from sfortis/openai_tts (MIT) — same approach Home Assistant's own
integrations (Nabu Casa ``hass_nabucasa.voice.process_tts_stream``,
ElevenLabs) use: detect sentence boundaries with ``sentence_stream``, run a
producer task that collects sentences while a consumer synthesises them, and
synthesise the first sentence alone so the first audio arrives as early as
possible.

Home Assistant hands a TTS entity an async generator of text rather than a
finished string, so that synthesis can start on the first sentence while a
conversation agent is still writing the rest. Draining that generator first
throws that away: nothing reaches the provider until the agent has finished,
and the user hears silence for as long as the agent takes to think.

``POST /v1/audio/speech`` takes ``input`` as one complete string and has no
way to append to an open request, so the only way to start early is to split
the text and issue more than one request. This module does the splitting and
stitches the resulting audio back into a single stream.
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncGenerator, AsyncIterable, Awaitable, Callable
from typing import Any

from sentence_stream import SentenceBoundaryDetector

_LOGGER = logging.getLogger(__name__)

# Audio formats this module can join into one continuous stream.
#
# ``pcm`` is raw signed 16-bit samples with no container, so responses
# concatenate as-is.
#
# ``mp3`` is a bare sequence of MPEG frames, which is why appending one
# response to another works; metadata is the only hazard, and
# ``_strip_mp3_metadata`` removes it from every response after the first.
#
# ``opus`` and ``flac`` declare their total sample count up front and stop
# there, so a second response is silently ignored. ``aac`` loses samples at
# the seam. Those are excluded, and the caller falls back to a single
# request for them.
PIPELINEABLE_FORMATS: frozenset[str] = frozenset({"pcm", "mp3"})

# How many sentences to put in each successive request.
#
# The first sentence goes alone so speech starts as early as possible.
# While it plays there is time to batch the next few, and after that
# every sentence already completed is sent together.
_SENTENCE_SCHEDULE: tuple[int, ...] = (1, 3)

# How long to wait, before the very first request, to see whether the
# text stream is already finished. Without this grace period the choice
# between "split it" and "send it whole" would come down to which
# coroutine the event loop happened to run first -- a real correctness
# issue: a plain speak service call must keep issuing exactly one request.
_COMPLETION_GRACE_S = 0.05

# A synthesis callback: given a piece of text, yield its audio bytes.
SynthesizeFn = Callable[[str], AsyncGenerator[bytes, None]]

# Somewhere to park the producer task. Passing the scheduler in keeps
# this module free of any Home Assistant import.
CreateTaskFn = Callable[[Awaitable[None], str], object]


_MP3_BITRATES_V1_L3 = (
    0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 0,
)
_MP3_BITRATES_V2_L3 = (
    0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 144, 160, 0,
)
_MP3_SAMPLE_RATES = {
    3: (44100, 48000, 32000),   # MPEG 1
    2: (22050, 24000, 16000),   # MPEG 2
    0: (11025, 12000, 8000),    # MPEG 2.5
}


def _mpeg_frame_length(header: bytes) -> int | None:
    """Byte length of the MPEG Layer III frame starting at ``header``.

    Returns None when the four bytes are not a usable frame header. Only
    Layer III is handled, which is the only layer any TTS backend emits.
    """
    if len(header) < 4:
        return None
    if header[0] != 0xFF or (header[1] & 0xE0) != 0xE0:
        return None  # missing frame sync

    version_bits = (header[1] >> 3) & 0x03
    layer_bits = (header[1] >> 1) & 0x03
    if layer_bits != 0x01:
        return None  # not Layer III

    bitrate_index = (header[2] >> 4) & 0x0F
    rate_index = (header[2] >> 2) & 0x03
    padding = (header[2] >> 1) & 0x01

    rates = _MP3_SAMPLE_RATES.get(version_bits)
    if rates is None or rate_index > 2:
        return None
    sample_rate = rates[rate_index]

    table = _MP3_BITRATES_V1_L3 if version_bits == 3 else _MP3_BITRATES_V2_L3
    bitrate = table[bitrate_index] * 1000
    if not bitrate or not sample_rate:
        return None  # free-format or reserved

    # MPEG 1 fits 1152 samples per frame, MPEG 2 and 2.5 fit 576.
    coefficient = 144 if version_bits == 3 else 72
    return (coefficient * bitrate // sample_rate) + padding


def _strip_mp3_metadata(data: bytes) -> bytes:
    """Remove container metadata so ``data`` is pure audio frames.

    Appending whole MP3 responses works because the format is just a run
    of frames, but each response may be wrapped in metadata that has no
    business appearing mid-stream: an ID3v2 tag at the front (ffmpeg
    writes one, so any backend that re-encodes through ffmpeg produces
    them), a Xing or Info frame as the first frame (left in place it
    describes the wrong audio), and an ID3v1 trailer in the last 128
    bytes. OpenAI's own responses carry none of these; this is for the
    self-hosted backends where that is not true.
    """
    start = 0
    end = len(data)

    if data[:3] == b"ID3" and len(data) >= 10:
        # Syncsafe integer: seven bits per byte. The size covers the tag
        # body only; a 2.4 tag may add a ten-byte footer, announced by
        # bit 0x10 of the flags, and the size field excludes it.
        size = (
            ((data[6] & 0x7F) << 21)
            | ((data[7] & 0x7F) << 14)
            | ((data[8] & 0x7F) << 7)
            | (data[9] & 0x7F)
        )
        footer = 10 if (data[5] & 0x10) else 0
        start = min(size + 10 + footer, end)

    if end - start >= 128 and data[end - 128:end - 125] == b"TAG":
        end -= 128

    # A Xing/Info marker lives inside the first frame, a little past its
    # header. Skip the whole frame when one is there.
    first = data[start:start + 4]
    frame_len = _mpeg_frame_length(first)
    if frame_len and start + frame_len <= end:
        frame = data[start:start + frame_len]
        if b"Xing" in frame[:64] or b"Info" in frame[:64]:
            start += frame_len

    return data[start:end]


class _SentenceCollector:
    """Turns a text stream into sentences, in the background.

    The generator is consumed by a task of its own so that synthesis of an
    earlier sentence overlaps with the agent still producing later ones.
    ``ready`` is set whenever sentences become available and once more when
    the stream ends, so a waiting consumer always wakes up. ``finished`` is
    set only at the very end, which lets the consumer ask "is more text
    still coming?" without racing the producer.
    """

    def __init__(self, message_gen: AsyncIterable[str]) -> None:
        self._message_gen = message_gen
        self._detector = SentenceBoundaryDetector()
        self._sentences: list[str] = []
        self.ready = asyncio.Event()
        self.finished = asyncio.Event()
        self.complete = False
        self.error: BaseException | None = None

    async def run(self) -> None:
        """Collect sentences until the text stream is exhausted."""
        try:
            async for chunk in self._message_gen:
                # Chunks arrive on token boundaries, not sentence ones,
                # so a chunk may hold several sentences or half of one.
                added = False
                for sentence in self._detector.add_chunk(chunk):
                    if sentence.strip():
                        self._sentences.append(sentence)
                        added = True
                if added:
                    self.ready.set()

            if (trailing := self._detector.finish()) and trailing.strip():
                self._sentences.append(trailing)
        except asyncio.CancelledError:
            raise
        except BaseException as err:
            # Store rather than raise: this runs detached, so the
            # consumer is the only place that can report it.
            self.error = err
            _LOGGER.exception("Text stream failed: %s", err)
        finally:
            self.complete = True
            self.ready.set()
            self.finished.set()

    def take(self) -> list[str]:
        """Return the sentences collected so far and clear the buffer."""
        taken = self._sentences[:]
        self._sentences.clear()
        return taken


async def pipelined_audio_stream(
    message_gen: AsyncIterable[str],
    synthesize: SynthesizeFn,
    audio_format: str,
    create_task: CreateTaskFn,
    stats: dict[str, Any] | None = None,
) -> AsyncGenerator[bytes, None]:
    """Yield one continuous audio stream, synthesising sentence by sentence.

    ``synthesize`` is called once per batch of sentences and must yield the
    audio bytes for the text it is given. It is responsible for validation,
    error classification and anything else engine-specific.

    When the whole text turns out to be available before the first request
    goes out, this collapses to a single ``synthesize`` call for the
    complete text -- the normal case for a plain speak service call, where
    Home Assistant wraps a string in a one-chunk generator, and it keeps
    that path byte-identical to not pipelining at all.

    ``audio_format`` must be in :data:`PIPELINEABLE_FORMATS`; the caller
    checks that before choosing this path.

    ``stats``, when given, is filled in as the run proceeds: ``requests``
    counts synthesis calls and ``single_request`` says whether the whole
    text went out in one.
    """
    if audio_format not in PIPELINEABLE_FORMATS:
        raise ValueError(f"format {audio_format!r} cannot be pipelined")

    collector = _SentenceCollector(message_gen)
    producer = create_task(collector.run(), "openai_compatible sentence collector")

    schedule = list(_SENTENCE_SCHEDULE)
    first_batch = True
    requests = 0
    if stats is not None:
        stats["requests"] = 0
        stats["single_request"] = False

    async def _passthrough(text: str) -> AsyncGenerator[bytes, None]:
        """Forward one response untouched, as the only response.

        Safe only when nothing follows, and worth it because it keeps the
        response arriving chunk by chunk instead of being buffered.
        """
        async for chunk in synthesize(text):
            yield chunk

    async def _emit_joined(text: str) -> AsyncGenerator[bytes, None]:
        """Run one synthesis request and yield audio that can be joined.

        An MP3 response may be wrapped in metadata that has to be found and
        removed, and finding it needs the whole response; buffering is
        bounded by one batch of sentences, and only the first batch is on
        the critical path for perceived latency. PCM has no header, so
        bytes go out as they arrive.
        """
        if audio_format == "mp3":
            parts = [chunk async for chunk in synthesize(text)]
            yield _strip_mp3_metadata(b"".join(parts))
            return
        # PCM has no header, so bytes can go out as they arrive.
        async for chunk in synthesize(text):
            yield chunk

    try:
        while True:
            await collector.ready.wait()

            if first_batch and not collector.complete:
                # Settle the "was the text complete all along?" question
                # before splitting anything. See _COMPLETION_GRACE_S.
                with contextlib.suppress(asyncio.TimeoutError, TimeoutError):
                    await asyncio.wait_for(
                        collector.finished.wait(), _COMPLETION_GRACE_S
                    )

            if not collector.complete:
                # Only clear while more text may still arrive, otherwise
                # the next wait would block forever.
                collector.ready.clear()

            pending = collector.take()
            if not pending:
                if collector.complete:
                    break
                continue

            if first_batch and collector.complete:
                # The entire text was ready before we sent anything, so
                # there is nothing to overlap with. One request for the
                # lot gives the provider full context and avoids any seam
                # in the audio.
                first_batch = False
                text = " ".join(pending).strip()
                if text:
                    requests += 1
                    if stats is not None:
                        stats["requests"] = requests
                        stats["single_request"] = True
                    _LOGGER.debug(
                        "Text was complete up front; single request for "
                        "%d sentence(s)", len(pending),
                    )
                    async for chunk in _passthrough(text):
                        yield chunk
                continue

            first_batch = False
            while pending:
                if schedule:
                    take = schedule.pop(0)
                    batch = pending[:take]
                    pending = pending[take:]
                else:
                    batch = pending
                    pending = []

                text = " ".join(batch).strip()
                if not text:
                    continue
                requests += 1
                if stats is not None:
                    stats["requests"] = requests
                    stats["single_request"] = False
                _LOGGER.debug(
                    "Synthesising batch of %d sentence(s) while text "
                    "continues to arrive", len(batch),
                )
                async for chunk in _emit_joined(text):
                    yield chunk

        if collector.error is not None:
            raise collector.error

        _LOGGER.info(
            "Pipelined stream complete: %d synthesis request(s)", requests
        )
    finally:
        cancel = getattr(producer, "cancel", None)
        if callable(cancel):
            cancel()
