"""A1111 prompt syntax, implemented from the documented behaviour.

Supported, in the order they are applied:

1. ``<lora:name:1>`` / ``<lora:name:unet:te>`` are lifted out of the text.
2. Prompt editing and alternation -- ``[a:b:0.4]``, ``[a::8]``, ``[:b:0.4]``,
   ``[a|b]`` -- turn the prompt into a *schedule*: a list of
   ``(last_step, text)`` pairs.
3. Each scheduled text is attention-parsed: ``(x)`` is x1.1, ``[x]`` is
   /1.1, ``(x:1.3)`` sets the weight outright, nesting multiplies, and
   ``\\(`` escapes a literal bracket.
4. The weighted fragments are tokenized and packed into 75-token chunks;
   ``BREAK`` forces the next chunk.
5. The chunks are encoded, and the per-token weights are applied to the
   encoder's *output* -- A1111's "Original" emphasis renormalises each chunk
   back to its unweighted mean afterwards, which is what keeps a heavily
   weighted prompt from drifting brighter or more saturated.

This is a clean-room implementation of the syntax, not a port: the parsers
below are hand-written scanners.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable

from ..core.log import get_logger

log = get_logger(__name__)

#: A1111's bracket multipliers.
ROUND_WEIGHT = 1.1
SQUARE_WEIGHT = 1.0 / 1.1

#: tokens per chunk, excluding the start/end tokens
CHUNK_TOKENS = 75

EMPHASIS_MODES = ("original", "no_norm", "comfy", "none")

#: the pieces of a lora tag, kept separate so that a second regex can capture
#: the keyword without the two patterns drifting apart.
_LORA_KEYWORDS = r"lora|lyco"
_LORA_BODY = r":([^:<>]+?)((?::[-+]?[0-9]*\.?[0-9]+){0,2})\s*>"
_LORA_RE = re.compile(rf"<(?:{_LORA_KEYWORDS}){_LORA_BODY}", re.IGNORECASE)
#: the same tag with the keyword captured as group 1 (name is 2, weights 3),
#: for rewriting a tag in place rather than stripping it.
LORA_TAG_RE = re.compile(rf"<({_LORA_KEYWORDS}){_LORA_BODY}", re.IGNORECASE)
_BREAK_RE = re.compile(r"\bBREAK\b")


# ---------------------------------------------------------------------------
# LoRA references
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LoraSpec:
    """``<lora:name:unet:te>`` -- ``te`` defaults to ``unet``, as in A1111."""

    name: str
    unet: float = 1.0
    te: float = 1.0

    def key(self) -> tuple[str, float, float]:
        return (self.name, round(self.unet, 4), round(self.te, 4))


def extract_loras(text: str) -> tuple[str, list[LoraSpec]]:
    """Strip ``<lora:...>`` tags out of *text* and return them separately."""
    specs: list[LoraSpec] = []

    def replace(match: re.Match) -> str:
        name = match.group(1).strip()
        numbers = [p for p in match.group(2).split(":") if p != ""]
        unet = float(numbers[0]) if numbers else 1.0
        te = float(numbers[1]) if len(numbers) > 1 else unet
        specs.append(LoraSpec(name=name, unet=unet, te=te))
        return ""

    cleaned = _LORA_RE.sub(replace, text or "")
    return cleaned, specs


# ---------------------------------------------------------------------------
# attention / emphasis
# ---------------------------------------------------------------------------
def parse_attention(text: str) -> list[tuple[str, float]]:
    """``"a (b:1.5) [c]"`` -> ``[("a ", 1.0), ("b", 1.5), (" ", 1.0), ("c", 0.909)]``.

    Unbalanced brackets are kept as literal characters rather than raising --
    people paste half-finished prompts all the time and a generation failing
    on a stray ``(`` would be worse than the obvious reading.
    """
    segments: list[list[Any]] = []
    round_open: list[int] = []
    square_open: list[int] = []
    buffer: list[str] = []

    def flush() -> None:
        if buffer:
            segments.append(["".join(buffer), 1.0])
            buffer.clear()

    def multiply(start: int, factor: float) -> None:
        for segment in segments[start:]:
            segment[1] *= factor

    index = 0
    length = len(text or "")
    while index < length:
        char = text[index]

        if char == "\\" and index + 1 < length:
            buffer.append(text[index + 1])
            index += 2
            continue

        if char == "(":
            flush()
            round_open.append(len(segments))
            index += 1
            continue

        if char == "[":
            flush()
            square_open.append(len(segments))
            index += 1
            continue

        if char == ")":
            flush()
            if round_open:
                multiply(round_open.pop(), ROUND_WEIGHT)
            else:
                segments.append([")", 1.0])
            index += 1
            continue

        if char == "]":
            flush()
            if square_open:
                multiply(square_open.pop(), SQUARE_WEIGHT)
            else:
                segments.append(["]", 1.0])
            index += 1
            continue

        if char == ":" and round_open:
            weight_match = re.compile(r":\s*([-+]?[0-9]*\.?[0-9]+)\s*\)").match(
                text, index
            )
            if weight_match is not None:
                flush()
                multiply(round_open.pop(), float(weight_match.group(1)))
                index = weight_match.end()
                continue

        buffer.append(char)
        index += 1

    flush()

    # An unclosed "(" or "[" leaves its contents unweighted, which is what the
    # user most likely meant by typing it.
    if not segments:
        segments.append(["", 1.0])

    merged: list[tuple[str, float]] = []
    for chunk, weight in segments:
        if merged and abs(merged[-1][1] - weight) < 1e-9:
            merged[-1] = (merged[-1][0] + chunk, weight)
        else:
            merged.append((chunk, weight))
    return [(t, round(w, 6)) for t, w in merged if t != ""]


# ---------------------------------------------------------------------------
# prompt editing / alternation
# ---------------------------------------------------------------------------
@dataclass
class _Text:
    text: str


@dataclass
class _Group:
    """A plain ``[...]`` that is de-emphasis, not editing. Re-emitted as-is."""

    children: list[Any] = field(default_factory=list)


@dataclass
class _Edit:
    before: list[Any]
    after: list[Any]
    when: float


@dataclass
class _Alternate:
    branches: list[list[Any]]


def _find_close(text: str, start: int) -> int:
    """Index of the ``]`` matching the ``[`` at *start*, or -1."""
    depth = 0
    index = start
    while index < len(text):
        char = text[index]
        if char == "\\":
            index += 2
            continue
        if char == "[":
            depth += 1
        elif char == "]":
            depth -= 1
            if depth == 0:
                return index
        index += 1
    return -1


def _split_top_level(text: str, separator: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    current: list[str] = []
    index = 0
    while index < len(text):
        char = text[index]
        if char == "\\" and index + 1 < len(text):
            current.append(char)
            current.append(text[index + 1])
            index += 2
            continue
        if char in "[(":
            depth += 1
        elif char in "])":
            depth -= 1
        if char == separator and depth == 0:
            parts.append("".join(current))
            current = []
        else:
            current.append(char)
        index += 1
    parts.append("".join(current))
    return parts


def _as_when(text: str) -> float | None:
    stripped = text.strip()
    if not stripped:
        return None
    try:
        value = float(stripped)
    except ValueError:
        return None
    return value


def _parse_nodes(text: str) -> list[Any]:
    nodes: list[Any] = []
    buffer: list[str] = []
    index = 0
    while index < len(text):
        char = text[index]
        if char == "\\" and index + 1 < len(text):
            buffer.append(char)
            buffer.append(text[index + 1])
            index += 2
            continue
        if char == "[":
            close = _find_close(text, index)
            if close < 0:
                buffer.append(char)
                index += 1
                continue
            inner = text[index + 1 : close]
            if buffer:
                nodes.append(_Text("".join(buffer)))
                buffer = []
            nodes.append(_parse_bracket(inner))
            index = close + 1
            continue
        buffer.append(char)
        index += 1
    if buffer:
        nodes.append(_Text("".join(buffer)))
    return nodes


def _parse_bracket(inner: str) -> Any:
    alternatives = _split_top_level(inner, "|")
    if len(alternatives) > 1:
        return _Alternate([_parse_nodes(part) for part in alternatives])

    parts = _split_top_level(inner, ":")
    if len(parts) >= 2:
        when = _as_when(parts[-1])
        if when is not None:
            if len(parts) == 2:
                # "[b:0.4]" -- nothing before, b after
                return _Edit([], _parse_nodes(parts[0]), when)
            before = _parse_nodes(parts[0])
            after = _parse_nodes(":".join(parts[1:-1]))
            return _Edit(before, after, when)

    # Not editing: ordinary de-emphasis, which the attention parser handles.
    return _Group(_parse_nodes(inner))


def _resolve_when(when: float, steps: int) -> int:
    if when <= 0:
        return 0
    if when < 1:
        return int(round(when * steps))
    return min(int(when), steps)


def _has_alternation(nodes: Iterable[Any]) -> bool:
    for node in nodes:
        if isinstance(node, _Alternate):
            return True
        if isinstance(node, _Group) and _has_alternation(node.children):
            return True
        if isinstance(node, _Edit) and (
            _has_alternation(node.before) or _has_alternation(node.after)
        ):
            return True
    return False


def _boundaries(nodes: Iterable[Any], steps: int, out: set[int]) -> None:
    for node in nodes:
        if isinstance(node, _Edit):
            resolved = _resolve_when(node.when, steps)
            if 0 < resolved < steps:
                out.add(resolved)
            _boundaries(node.before, steps, out)
            _boundaries(node.after, steps, out)
        elif isinstance(node, _Group):
            _boundaries(node.children, steps, out)
        elif isinstance(node, _Alternate):
            for branch in node.branches:
                _boundaries(branch, steps, out)


def _render(nodes: Iterable[Any], step: int, steps: int) -> str:
    out: list[str] = []
    for node in nodes:
        if isinstance(node, _Text):
            out.append(node.text)
        elif isinstance(node, _Group):
            out.append("[" + _render(node.children, step, steps) + "]")
        elif isinstance(node, _Edit):
            resolved = _resolve_when(node.when, steps)
            chosen = node.before if step <= resolved else node.after
            out.append(_render(chosen, step, steps))
        elif isinstance(node, _Alternate):
            branch = node.branches[(step - 1) % len(node.branches)]
            out.append(_render(branch, step, steps))
    return "".join(out)


def parse_schedules(text: str, steps: int) -> list[tuple[int, str]]:
    """``[(last_step, text), ...]`` covering steps 1..*steps*.

    A prompt with no editing gives exactly one entry, ``[(steps, text)]``.
    """
    steps = max(1, int(steps))
    nodes = _parse_nodes(text or "")

    if _has_alternation(nodes):
        candidates = set(range(1, steps + 1))
    else:
        candidates = set()
        _boundaries(nodes, steps, candidates)
    candidates.add(steps)

    schedule: list[tuple[int, str]] = []
    for boundary in sorted(candidates):
        rendered = _render(nodes, boundary, steps)
        if schedule and schedule[-1][1] == rendered:
            schedule[-1] = (boundary, rendered)
        else:
            schedule.append((boundary, rendered))
    return schedule


# ---------------------------------------------------------------------------
# tokenizing
# ---------------------------------------------------------------------------
def _sub_tokenizers(tokenizer: Any) -> dict[str, Any]:
    """``{"l": SDTokenizer, "g": SDTokenizer}`` for whatever arch this is."""
    from comfy.sd1_clip import SDTokenizer

    found: dict[str, Any] = {}
    for attribute in dir(tokenizer):
        if not attribute.startswith("clip_"):
            continue
        value = getattr(tokenizer, attribute, None)
        if isinstance(value, SDTokenizer):
            found[attribute[len("clip_") :]] = value
    return found


def tokenize_weighted(sub_tokenizer: Any, text: str, emphasis: str = "original"):
    """Pack *text* into 75-token chunks of ``(token, weight)``.

    ``BREAK`` ends the current chunk early (padded out), exactly like A1111.
    Bare filenames that match a file in ``models/embeddings`` are expanded to
    their embedding vectors, so ``badhandv4`` works without the
    ``embedding:`` prefix comfy requires.
    """
    start = sub_tokenizer.start_token
    end = sub_tokenizer.end_token
    pad = sub_tokenizer.pad_token
    max_length = sub_tokenizer.max_length
    body = max_length - (1 if start is not None else 0) - (1 if end is not None else 0)

    chunks: list[list[tuple[Any, float]]] = []
    current: list[tuple[Any, float]] = []

    def close(force_pad: bool = True) -> None:
        nonlocal current
        chunk: list[tuple[Any, float]] = []
        if start is not None:
            chunk.append((start, 1.0))
        chunk.extend(current)
        if end is not None:
            chunk.append((end, 1.0))
        if force_pad:
            while len(chunk) < max_length:
                chunk.append((pad, 1.0))
        chunks.append(chunk)
        current = []

    for raw_segment, weight in parse_attention(text or ""):
        pieces = _BREAK_RE.split(raw_segment)
        for position, piece in enumerate(pieces):
            if position > 0:
                close()
            for token in _tokens_for(sub_tokenizer, piece):
                if len(current) >= body:
                    close()
                current.append((token, weight))

    close()
    return chunks


def _tokens_for(sub_tokenizer: Any, piece: str) -> list[Any]:
    """Token ids for *piece*, expanding bare embedding filenames."""
    if not piece:
        return []

    tokens: list[Any] = []
    for word in re.split(r"(\s+)", piece):
        if not word.strip():
            if word:
                tokens.extend(_raw_tokens(sub_tokenizer, word))
            continue

        embedding = _maybe_embedding(sub_tokenizer, word)
        if embedding is not None:
            tokens.extend(embedding)
            continue
        tokens.extend(_raw_tokens(sub_tokenizer, word))
    return tokens


def _raw_tokens(sub_tokenizer: Any, word: str) -> list[int]:
    stop = -1 if sub_tokenizer.tokenizer_adds_end_token else None
    ids = sub_tokenizer.tokenizer(word)["input_ids"]
    return list(ids[sub_tokenizer.tokens_start : stop])


#: lower-cased stems of the files in models/embeddings, so that testing a word
#: against them is a dict lookup instead of half a dozen stat() calls.
_embedding_names: set[str] | None = None

#: whether the miss-triggered rescan has already been spent for the current
#: cache generation, so an ordinary prompt cannot cause one walk per word.
_embedding_rescanned = False


def invalidate_embedding_cache() -> None:
    """Called by :mod:`lunar.engine.models` when the folders are rescanned."""
    global _embedding_names, _embedding_rescanned
    _embedding_names = None
    _embedding_rescanned = False


def _read_embedding_names() -> set[str]:
    from .models import folders

    names: set[str] = set()
    for directory in folders("embeddings"):
        if not directory.is_dir():
            continue
        for path in directory.rglob("*"):
            if path.is_file():
                names.add(path.stem.lower())
                names.add(path.name.lower())
    return names


def _known_embeddings() -> set[str]:
    global _embedding_names
    if _embedding_names is None:
        _embedding_names = _read_embedding_names()
    return _embedding_names


def _is_known_embedding(name: str) -> bool:
    """Membership test that re-reads the folder once before saying no.

    An embedding dropped in while Lunar was running would otherwise stay
    invisible until the user hit Refresh. The rescan is spent at most once
    per cache generation, so a prompt full of ordinary words costs nothing.
    """
    global _embedding_names, _embedding_rescanned

    if name in _known_embeddings():
        return True
    if _embedding_rescanned:
        return False
    _embedding_rescanned = True
    fresh = _read_embedding_names()
    if fresh != _embedding_names:
        log.info("embeddings folder rescanned: %s file name(s) known", len(fresh))
    _embedding_names = fresh
    return name in fresh


def _maybe_embedding(sub_tokenizer: Any, word: str) -> list[Any] | None:
    """Textual-inversion vectors for a bare filename, or ``None``."""
    if sub_tokenizer.embedding_directory is None:
        return None

    identifier = sub_tokenizer.embedding_identifier
    name = word[len(identifier) :] if word.lower().startswith(identifier) else word
    name = name.strip().strip(",.")
    if not name or not re.fullmatch(r"[\w\-. ]+", name):
        return None
    if not _is_known_embedding(name.lower()):
        return None

    try:
        embed, _, _ = sub_tokenizer._try_get_embedding(name)
    except Exception:  # pragma: no cover - a corrupt .pt must not kill a job
        log.warning("embedding %r could not be read", name)
        return None
    if embed is None:
        return None
    if len(embed.shape) == 1:
        return [embed]
    return [embed[i] for i in range(embed.shape[0])]


# ---------------------------------------------------------------------------
# encoding
# ---------------------------------------------------------------------------
def _strip_weights(chunks):
    return [[(token, 1.0) for token, _ in chunk] for chunk in chunks]


def _apply_emphasis(cond, weights: list[float], chunk_length: int, mode: str):
    """A1111 emphasis, applied to the encoder output.

    ``original``  multiply, then rescale each chunk to its unweighted mean.
    ``no_norm``   multiply and leave it.
    """
    import torch

    if mode == "none" or not weights:
        return cond
    if all(abs(w - 1.0) < 1e-6 for w in weights):
        return cond

    weight_tensor = torch.tensor(
        weights[: cond.shape[1]], dtype=cond.dtype, device=cond.device
    )
    if weight_tensor.shape[0] < cond.shape[1]:  # pragma: no cover - defensive
        pad = torch.ones(
            cond.shape[1] - weight_tensor.shape[0],
            dtype=cond.dtype,
            device=cond.device,
        )
        weight_tensor = torch.cat([weight_tensor, pad])

    out = cond.clone()
    for offset in range(0, cond.shape[1], chunk_length):
        end = min(offset + chunk_length, cond.shape[1])
        block = out[:, offset:end]
        block_weights = weight_tensor[offset:end].view(1, -1, 1)
        original_mean = block.mean()
        block = block * block_weights
        if mode == "original":
            new_mean = block.mean()
            if float(new_mean.abs()) > 1e-8:
                block = block * (original_mean / new_mean)
        out[:, offset:end] = block
    return out


def encode_chunks(clip: Any, text: str, emphasis: str = "original"):
    """Encode one prompt string into ``(cond, extra)``.

    *extra* is the dict that rides along with the conditioning: normally just
    ``pooled_output``, but a text encoder may hand back more than that --
    Anima's returns the T5 ids and weights its adapter needs -- so the whole
    of what comfy produced is carried rather than the first two values.
    """
    emphasis = (emphasis or "original").lower()
    if emphasis not in EMPHASIS_MODES:
        emphasis = "original"

    subs = _sub_tokenizers(clip.tokenizer)
    if not subs:
        # Not CLIP: comfy's own tokenizer already applies the weights, and
        # ``return_dict`` is the only call that keeps whatever extra
        # conditioning keys the encoder produced.
        log.debug(
            "no CLIP sub-tokenizers on %s; using comfy's own parsing",
            type(clip.tokenizer).__name__,
        )
        tokens = clip.tokenize(text or "")
        out = clip.encode_from_tokens(tokens, return_pooled=True, return_dict=True)
        cond = out.pop("cond")
        return cond, out

    per_key = {key: tokenize_weighted(sub, text, emphasis) for key, sub in subs.items()}

    # Every encoder must see the same number of chunks or the outputs cannot
    # be concatenated; pad the short ones with empty chunks.
    chunk_count = max(len(chunks) for chunks in per_key.values())
    for key, chunks in per_key.items():
        sub = subs[key]
        while len(chunks) < chunk_count:
            filler: list[tuple[Any, float]] = []
            if sub.start_token is not None:
                filler.append((sub.start_token, 1.0))
            if sub.end_token is not None:
                filler.append((sub.end_token, 1.0))
            while len(filler) < sub.max_length:
                filler.append((sub.pad_token, 1.0))
            chunks.append(filler)

    if emphasis == "comfy":
        tokens = dict(per_key)
        return clip.encode_from_tokens(tokens, return_pooled=True)

    reference_key = "g" if "g" in per_key else next(iter(per_key))
    weights = [weight for chunk in per_key[reference_key] for _, weight in chunk]
    chunk_length = subs[reference_key].max_length

    tokens = {key: _strip_weights(chunks) for key, chunks in per_key.items()}
    cond, pooled = clip.encode_from_tokens(tokens, return_pooled=True)
    cond = _apply_emphasis(cond, weights, chunk_length, emphasis)
    return cond, pooled


def encode(
    clip: Any,
    text: str,
    steps: int = 20,
    emphasis: str = "original",
    clip_skip: int = 2,
    min_clip_skip: int = 1,
    supports_clip_skip: bool = True,
) -> list[list[Any]]:
    """Full A1111 prompt -> comfy conditioning.

    A scheduled prompt becomes several conditionings carrying
    ``start_percent`` / ``end_percent``, which is how comfy expresses "this
    text applies between step 4 and step 12".

    ``min_clip_skip`` is the arch's floor: SDXL's text encoders are trained on
    the penultimate layer, so a requested clip skip of 1 there still means
    layer -2. SD 1.x has no such floor.

    ``supports_clip_skip`` is False on a family whose text encoder is not CLIP
    at all (Anima's Qwen3, say). There is no layer to stop short of there, and
    asking for one would either be ignored or break the encode, so the
    request's clip skip is simply not applied.
    """
    clip = clip.clone()
    if supports_clip_skip and clip_skip and int(clip_skip) >= 1:
        layer = max(int(clip_skip or 1), int(min_clip_skip or 1))
        clip.clip_layer(-layer)

    schedule = parse_schedules(text or "", steps)
    total = max(1, int(steps))

    conditioning: list[list[Any]] = []
    previous = 0
    for last_step, segment_text in schedule:
        cond, produced = encode_chunks(clip, segment_text, emphasis)
        # Either a bare pooled tensor (the CLIP path) or the whole extra dict
        # comfy built (everything else).
        extra: dict[str, Any] = (
            dict(produced)
            if isinstance(produced, dict)
            else {"pooled_output": produced}
        )
        if len(schedule) > 1:
            extra["start_percent"] = previous / total
            extra["end_percent"] = last_step / total
        conditioning.append([cond, extra])
        previous = last_step
    return conditioning
