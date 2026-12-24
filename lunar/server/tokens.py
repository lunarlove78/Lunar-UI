"""The prompt token counter behind the "N/75" readout.

CLIP's text encoder sees 75 tokens per chunk plus a start and an end token.
A1111 counts a prompt the way it will actually be encoded: every chunk but
the last one counts as a full 75 (``BREAK`` and the comma-aware wrap pad
them out), and the limit shown is 75 x the number of chunks -- "N/75",
"N/150", and so on.

Only the tokenizer is loaded here, from the vendored
``vendor/comfyui/comfy/sd1_tokenizer`` -- the same vocab and merges the
worker encodes with. It is built with the ``tokenizers`` library directly
rather than through ``transformers.CLIPTokenizer``, because importing that
class pulls torch into the server process; the configuration below is the
one transformers' own CLIP converter uses, and produces identical counts
(``tests/test_tokens.py`` pins a handful of them).
"""

from __future__ import annotations

import re
import threading
from typing import Any

from ..core import paths
from ..core.log import get_logger

log = get_logger(__name__)

#: tokens per chunk, excluding the start/end tokens
CHUNK_TOKENS = 75

TOKENIZER_DIR = paths.VENDOR_DIR / "comfyui" / "comfy" / "sd1_tokenizer"

_BREAK_RE = re.compile(r"\bBREAK\b")
_FALLBACK_LORA_RE = re.compile(
    r"<(?:lora|lyco):([^:<>]+?)((?::[-+]?[0-9]*\.?[0-9]+){0,2})\s*>",
    re.IGNORECASE,
)
_FALLBACK_WEIGHT_RE = re.compile(r":\s*[-+]?[0-9]*\.?[0-9]+\s*(?=[)\]])")

_tokenizer: Any = None
_tokenizer_lock = threading.Lock()


# ---------------------------------------------------------------------------
# the tokenizer
# ---------------------------------------------------------------------------
#: CLIP's own pre-tokenizer pattern (openai/CLIP's ``simple_tokenizer``).
CLIP_SPLIT_PATTERN = (
    r"""'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+"""
)


def _build_tokenizer() -> Any:
    vocab = TOKENIZER_DIR / "vocab.json"
    merges = TOKENIZER_DIR / "merges.txt"
    if not vocab.is_file() or not merges.is_file():
        raise RuntimeError(f"no CLIP tokenizer at {TOKENIZER_DIR}")

    from tokenizers import (
        Regex,
        Tokenizer,
        decoders,
        models,
        normalizers,
        pre_tokenizers,
    )

    tokenizer = Tokenizer(
        models.BPE.from_file(
            str(vocab),
            str(merges),
            dropout=None,
            continuing_subword_prefix="",
            end_of_word_suffix="</w>",
            fuse_unk=False,
            unk_token="<|endoftext|>",
        )
    )
    tokenizer.normalizer = normalizers.Sequence(
        [
            normalizers.NFC(),
            normalizers.Replace(Regex(r"\s+"), " "),
            normalizers.Lowercase(),
        ]
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(
                Regex(CLIP_SPLIT_PATTERN), behavior="removed", invert=True
            ),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tokenizer.decoder = decoders.ByteLevel()
    return tokenizer


def tokenizer() -> Any:
    """The CLIP tokenizer, built once and kept."""
    global _tokenizer
    with _tokenizer_lock:
        if _tokenizer is None:
            _tokenizer = _build_tokenizer()
            log.info("CLIP tokenizer loaded from %s", TOKENIZER_DIR)
        return _tokenizer


def _tokenize(text: str) -> int:
    if not text.strip():
        return 0
    # No start/end token: the "75" in "N/75" already excludes them.
    return len(tokenizer().encode(text, add_special_tokens=False).ids)


# ---------------------------------------------------------------------------
# prompt syntax
# ---------------------------------------------------------------------------
def _parser() -> Any | None:
    """Lunar's own prompt parser, when it can be imported without torch."""
    try:
        from ..engine import prompt as prompt_module
    except Exception:  # pragma: no cover - only if the engine grows a torch import
        return None
    return prompt_module


def strip_loras(text: str) -> str:
    parser = _parser()
    if parser is not None:
        cleaned, _ = parser.extract_loras(text)
        return cleaned
    return _FALLBACK_LORA_RE.sub("", text or "")


def variants(text: str, steps: int) -> list[str]:
    """Every text the scheduler would produce for ``[a:b:x]`` / ``[a|b]``."""
    parser = _parser()
    if parser is not None:
        try:
            scheduled = parser.parse_schedules(text, max(1, steps))
        except Exception:  # pragma: no cover - never fail a keystroke
            return [text]
        return [rendered for _, rendered in scheduled] or [text]
    return [text]


def plain_text(text: str) -> str:
    """Drop emphasis brackets, keep the words they weighted."""
    parser = _parser()
    if parser is not None:
        return "".join(piece for piece, _ in parser.parse_attention(text))
    stripped = _FALLBACK_WEIGHT_RE.sub("", text or "")
    return re.sub(r"(?<!\\)[()\[\]]", "", stripped).replace("\\", "")


# ---------------------------------------------------------------------------
# counting
# ---------------------------------------------------------------------------
def _chunks_for(text: str) -> list[int]:
    """Token counts per 75-token chunk, with ``BREAK`` forcing a new one."""
    chunks: list[int] = []
    for segment in _BREAK_RE.split(strip_loras(text)):
        remaining = _tokenize(plain_text(segment))
        while remaining > CHUNK_TOKENS:
            chunks.append(CHUNK_TOKENS)
            remaining -= CHUNK_TOKENS
        chunks.append(remaining)
    return chunks or [0]


def _lora_re() -> Any:
    parser = _parser()
    return getattr(parser, "_LORA_RE", None) or _FALLBACK_LORA_RE


def _without_loras(raw: str) -> tuple[str, list[int]]:
    """*raw* with its lora tags gone, and each kept character's raw index."""
    kept: list[str] = []
    where: list[int] = []
    cursor = 0
    for match in _lora_re().finditer(raw):
        for index in range(cursor, match.start()):
            kept.append(raw[index])
            where.append(index)
        cursor = match.end()
    for index in range(cursor, len(raw)):
        kept.append(raw[index])
        where.append(index)
    return "".join(kept), where


_WEIGHT_TAIL_RE = re.compile(r":\s*[-+]?[0-9]*\.?[0-9]+\s*\)")


def _without_emphasis(text: str, where: list[int]) -> tuple[str, list[int]]:
    """Drop the emphasis syntax, the way :func:`plain_text` does.

    The rules are the character-level ones ``prompt.parse_attention`` walks --
    escapes keep their second character, brackets and a ``:weight)`` tail go --
    so the kept characters, and with them the raw offsets, line up with the
    text that gets tokenized.
    """
    kept: list[str] = []
    marks: list[int] = []
    depth = 0
    index = 0
    length = len(text)
    while index < length:
        char = text[index]
        if char == "\\" and index + 1 < length:
            kept.append(text[index + 1])
            marks.append(where[index + 1])
            index += 2
            continue
        if char in "([":
            depth += 1 if char == "(" else 0
            index += 1
            continue
        if char in ")]":
            if char == ")" and depth:
                depth -= 1
            index += 1
            continue
        if char == ":" and depth:
            tail = _WEIGHT_TAIL_RE.match(text, index)
            if tail is not None:
                depth -= 1
                index = tail.end()
                continue
        kept.append(char)
        marks.append(where[index])
        index += 1
    return "".join(kept), marks


def _plain_with_map(raw: str) -> tuple[str, list[int]]:
    """What the tokenizer sees, plus the raw index of every character in it."""
    text, where = _without_loras(raw or "")
    return _without_emphasis(text, where)


def _raw_end(where: list[int], stop: int, fallback: int) -> int:
    """The raw offset just past the processed character before *stop*."""
    if stop <= 0 or not where:
        return fallback
    return where[min(stop, len(where)) - 1] + 1


def chunk_spans(raw: str, chunk: int | None = CHUNK_TOKENS) -> list[list[int]]:
    """``[[start, end], ...]`` character offsets into *raw*, one per chunk.

    The spans partition the whole raw text, so the caller can paint them end to
    end: a chunk runs to just past its last token (or just past the ``BREAK``
    that closed it), and the last one runs to the end of the text. ``chunk`` of
    0 or ``None`` means no chunking at all, and gets an empty list.
    """
    raw = raw or ""
    size = int(chunk or 0)
    if size <= 0 or not raw.strip():
        return []

    text, where = _plain_with_map(raw)
    if not text.strip():
        return []

    # every BREAK-separated segment, with the raw offset its BREAK ends at
    segments: list[tuple[str, list[int], int | None]] = []
    cursor = 0
    for match in _BREAK_RE.finditer(text):
        segments.append(
            (
                text[cursor : match.start()],
                where[cursor : match.start()],
                _raw_end(where, match.end(), len(raw)),
            )
        )
        cursor = match.end()
    segments.append((text[cursor:], where[cursor:], None))

    encoder = tokenizer()
    spans: list[list[int]] = []
    start = 0
    for segment, marks, break_end in segments:
        offsets = (
            encoder.encode(segment, add_special_tokens=False).offsets
            if segment.strip()
            else []
        )
        for first in range(0, len(offsets), size):
            group = offsets[first : first + size]
            last = min(group[-1][1], len(marks))
            end = _raw_end(marks, last, start)
            if first + size < len(offsets):  # a full chunk, more to come
                spans.append([start, max(start, end)])
                start = max(start, end)
        if break_end is not None:
            spans.append([start, max(start, break_end)])
            start = max(start, break_end)
    spans.append([start, len(raw)])
    return spans


def _count_variant(text: str) -> tuple[int, int]:
    chunks = _chunks_for(text)
    tokens = CHUNK_TOKENS * (len(chunks) - 1) + chunks[-1]
    limit = CHUNK_TOKENS * max(1, len(chunks))
    return tokens, limit


def count(
    text: str, steps: int = 20, chunk: int | None = CHUNK_TOKENS
) -> dict[str, Any]:
    """``{"tokens", "limit", "chunks"}`` for *text*.

    ``tokens``/``limit`` are the worst case over the schedule, the way A1111
    counts. ``chunks`` is where the chunks fall in the text as typed -- the
    plain variant, since that is what is on screen -- as ``[start, end]``
    character offsets, or ``[]`` when *chunk* is 0/``None``.
    """
    best = (0, CHUNK_TOKENS)
    for variant in variants(text or "", steps):
        candidate = _count_variant(variant)
        if candidate > best:
            best = candidate
    return {
        "tokens": best[0],
        "limit": best[1],
        "chunks": chunk_spans(text or "", chunk),
    }
