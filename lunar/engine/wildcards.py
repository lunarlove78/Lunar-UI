"""Wildcards: ``__Name__`` in a prompt becomes one word from a saved list.

Mostly pure text work, so the pipeline and the tests share it; only the
conditioning stacker at the bottom touches torch, and it imports it lazily.

How a word is drawn
-------------------
Every place a card appears draws on its own. Within one image, repeats of the
same card draw *without replacement*: ``__Hair__, __Hair__`` gives two
different words while the list lasts, then the list starts over. The draws for
a card come from one ``random.Random`` seeded with ``"{seed}:{name}"``, where
*seed* is

* the image seed, when the card is random (the default): each image of a
  batch draws its own words, and the same image seed always draws the same;
* the card's own seed, when one is set: every image draws the same words.

``random.Random`` is seeded from a string, which Python hashes with sha512
rather than ``hash()``, so a draw does not move between runs, and the global
RNG is never touched. The first draw of a card is ``Random(...).choice(words)``,
exactly what a single use drew before repeats were made distinct, so a prompt
that uses each card once resolves as it always did.

A card is either a plain list of words (random) or
``{"words": [...], "seed": int | None}`` (see :func:`lunar.server.wildcards.lists`).

Nested wildcards (a word that is itself ``__Other__``), wildcard files on disk
and weighted picks are not supported.
"""

from __future__ import annotations

import math
import random
import re
from typing import Any, Mapping

#: one wildcard reference; the name is what the store allows
PATTERN = re.compile(r"__([A-Za-z0-9_]+?)__")

#: the request fields a wildcard may appear in
PROMPT_FIELDS = ("prompt", "negative_prompt", "hr_prompt", "hr_negative_prompt")


def _card(value: Any) -> tuple[list[str], int | None]:
    """``(words, seed)`` of one card, whichever shape it came in."""
    seed = None
    if isinstance(value, Mapping):
        raw_seed = value.get("seed")
        if raw_seed is not None and not isinstance(raw_seed, bool):
            try:
                seed = int(raw_seed)
            except (TypeError, ValueError):
                seed = None
        value = value.get("words")
    if isinstance(value, str):
        value = [value]
    clean = [str(word).strip() for word in (value or []) if str(word).strip()]
    return clean, seed


def _lookup(
    lists: Mapping[str, Any] | None,
) -> dict[str, tuple[list[str], int | None]]:
    """Name (case folded) to its usable words and its own seed (None = random)."""
    table: dict[str, tuple[list[str], int | None]] = {}
    for name, value in (lists or {}).items():
        words, seed = _card(value)
        if words:
            table[str(name).casefold()] = (words, seed)
    return table


def has_wildcards(text: str | None) -> bool:
    return bool(text) and PATTERN.search(text) is not None


class _Draw:
    """The successive words one card hands out within one image.

    Without replacement: each word comes up once before any comes up again.
    A word listed twice weighs double on a draw, but once drawn every copy
    leaves the pool, so a repeat still means the list ran out.
    """

    def __init__(self, name: str, words: list[str], seed: int) -> None:
        self.rng = random.Random(f"{int(seed)}:{name.casefold()}")
        self.words = words
        self.left: list[int] = []

    def next(self) -> str:
        if not self.left:
            self.left = list(range(len(self.words)))
        # randrange(len) is what choice() uses, so the first draw is choice().
        word = self.words[self.left.pop(self.rng.randrange(len(self.left)))]
        self.left = [index for index in self.left if self.words[index] != word]
        return word


def pick(name: str, words: list[str], seed: int) -> str:
    """The first word *seed* draws for wildcard *name*. Never touches the global RNG."""
    return _Draw(name, words, seed).next()


def expand(
    prompt: str,
    lists: Mapping[str, Any] | None,
    seed: int,
    draws: dict[str, _Draw] | None = None,
) -> tuple[str, list[str]]:
    """Replace every known ``__Name__`` in *prompt*.

    *seed* is the image seed; a card with its own seed uses that instead.
    *draws* carries the without-replacement state across several fields of
    one image (see :func:`resolve_prompts`); left out, *prompt* starts fresh.

    Returns the new text and the names that matched no list, in the order
    they first appear. An unknown reference is left exactly as written.
    """
    if not prompt:
        return prompt or "", []
    table = _lookup(lists)
    unknown: list[str] = []
    state: dict[str, _Draw] = {} if draws is None else draws

    def replace(match: re.Match) -> str:
        name = match.group(1)
        found = table.get(name.casefold())
        if found is None:
            if name not in unknown:
                unknown.append(name)
            return match.group(0)
        words, own_seed = found
        key = name.casefold()
        if key not in state:
            state[key] = _Draw(name, words, seed if own_seed is None else own_seed)
        return state[key].next()

    return PATTERN.sub(replace, prompt), unknown


def request_has_wildcards(fields: Mapping[str, Any]) -> bool:
    return any(has_wildcards(str(fields.get(key) or "")) for key in PROMPT_FIELDS)


def split_batch(request: Any, spec: Any, image_seed: int) -> list[tuple[Any, Any, list[str]]]:
    """How one batch of *request* runs: ``[(request, seed spec, unknown names)]``.

    Without a wildcard in any prompt field it is the batch as it was, one run.
    With one, it is one entry per image with ``batch_size`` 1: image *i* gets
    its own copy of the request with the words drawn from ``image_seed + i``,
    and the seed and subseed it would have had at index *i* of the batch
    (noise is drawn per image from seed + index, so the pixels match).
    *request* and *spec* are dataclasses; both are copied, never changed.

    The pipeline first tries to run these entries as one sampler pass with
    stacked conditioning (:func:`stack_conditioning`) and only runs them one
    by one when that cannot be done safely.
    """
    import dataclasses

    fields = {key: getattr(request, key, "") for key in PROMPT_FIELDS}
    if not request_has_wildcards(fields):
        return [(request, spec, [])]
    lists = getattr(request, "wildcards", None) or {}
    runs: list[tuple[Any, Any, list[str]]] = []
    for index in range(max(1, int(request.batch_size))):
        changed, unknown = resolve_prompts(fields, lists, int(image_seed) + index)
        one = dataclasses.replace(request, batch_size=1, **changed)
        one_spec = dataclasses.replace(
            spec, seed=spec.seed + index, subseed=spec.subseed + index
        )
        runs.append((one, one_spec, unknown))
    return runs


def resolve_prompts(
    fields: Mapping[str, Any], lists: Mapping[str, Any] | None, seed: int
) -> tuple[dict[str, str], list[str]]:
    """The prompt fields of one image with its wildcards drawn.

    Each field starts its own draws, so a card in the prompt and in the hires
    prompt lands on the same first word (the hires pass refines the same
    picture); repeats inside one field are what draw distinct words.
    Only the fields that changed come back, ready for ``dataclasses.replace``.
    The second value is every unknown name across all of them.
    """
    changed: dict[str, str] = {}
    unknown: list[str] = []
    for key in PROMPT_FIELDS:
        text = str(fields.get(key) or "")
        if not has_wildcards(text):
            continue
        resolved, missing = expand(text, lists, seed)
        if resolved != text:
            changed[key] = resolved
        for name in missing:
            if name not in unknown:
                unknown.append(name)
    return changed, unknown


# ---------------------------------------------------------------------------
# one sampler pass for a batch of different prompts
#
# Each image's prompt is encoded on its own (``prompt.encode`` gives
# ``[[cond, extra], ...]``, one entry per schedule segment) and the entries
# are stacked along the batch so the conditioning batch equals the latent
# batch. comfy then uses image i's conditioning for image i:
# ``comfy.utils.repeat_to_batch_size`` leaves a cond whose batch already
# matches alone, and SDXL's ``encode_adm`` builds ``y`` per row of
# ``pooled_output``.
# ---------------------------------------------------------------------------

#: the extra keys this stacker understands; anything else falls back
KNOWN_EXTRAS = frozenset({"pooled_output", "start_percent", "end_percent"})

#: comfy's own limit on repeat padding (``CONDCrossAttn.can_concat``)
MAX_REPEAT = 4


def stack_conditioning(
    per_image: list[list[list[Any]]], repeat_ok: bool
) -> list[list[Any]] | None:
    """One conditioning with batch ``len(per_image)``, or ``None`` when unsafe.

    Every image must have the same number of entries with the same
    ``start_percent`` / ``end_percent``, only :data:`KNOWN_EXTRAS`, a 3-D cond
    of batch 1 and matching width, and a ``pooled_output`` that is either a
    batch-1 tensor of one shape everywhere or None everywhere.

    Token lengths that differ are padded the way comfy's ``CONDCrossAttn``
    does it: each cond is repeated along the tokens up to the lcm of the
    lengths, which leaves cross-attention's result unchanged. That only holds
    for models whose text goes through plain cross-attention, so it is done
    only when *repeat_ok*; otherwise different lengths fall back. A repeat
    factor over :data:`MAX_REPEAT` falls back too, as comfy refuses it.

    When every image's conditioning is the same, the first one comes back
    unchanged (batch 1), exactly what a plain batch would have used.
    """
    import torch

    if not per_image:
        return None
    first = per_image[0]
    if not isinstance(first, list) or not first:
        return None
    if all(_same_conditioning(first, other) for other in per_image[1:]):
        return first

    count = len(first)
    if any(not isinstance(conds, list) or len(conds) != count for conds in per_image):
        return None

    out: list[list[Any]] = []
    for slot in range(count):
        entries = [conds[slot] for conds in per_image]
        if any(not isinstance(e, (list, tuple)) or len(e) != 2 for e in entries):
            return None
        tensors = [e[0] for e in entries]
        extras = [e[1] for e in entries]
        if any(not isinstance(x, dict) for x in extras):
            return None
        keys = set(extras[0].keys())
        if not keys <= KNOWN_EXTRAS or any(set(x.keys()) != keys for x in extras):
            return None
        for timing in ("start_percent", "end_percent"):
            if timing in keys and any(x[timing] != extras[0][timing] for x in extras):
                return None

        # the text tensors
        if any(not torch.is_tensor(t) or t.ndim != 3 or t.shape[0] != 1 for t in tensors):
            return None
        head = tensors[0]
        if any(
            t.shape[2] != head.shape[2] or t.dtype != head.dtype or t.device != head.device
            for t in tensors
        ):
            return None
        lengths = [int(t.shape[1]) for t in tensors]
        if len(set(lengths)) > 1:
            if not repeat_ok or min(lengths) < 1:
                return None
            target = math.lcm(*lengths)
            if target // min(lengths) > MAX_REPEAT:
                return None
            tensors = [t.repeat(1, target // t.shape[1], 1) for t in tensors]
        cond = torch.cat(tensors, dim=0)

        extra: dict[str, Any] = {}
        if "pooled_output" in keys:
            pooled = [x["pooled_output"] for x in extras]
            if all(p is None for p in pooled):
                extra["pooled_output"] = None
            elif all(torch.is_tensor(p) for p in pooled):
                if any(p.ndim < 1 or p.shape[0] != 1 or p.shape != pooled[0].shape for p in pooled):
                    return None
                extra["pooled_output"] = torch.cat(pooled, dim=0)
            else:
                return None
        for timing in ("start_percent", "end_percent"):
            if timing in keys:
                extra[timing] = extras[0][timing]
        out.append([cond, extra])
    return out


def _same_conditioning(a: Any, b: Any) -> bool:
    """True when *a* and *b* are the same conditioning, tensor for tensor."""
    import torch

    if a is b:
        return True
    if torch.is_tensor(a) or torch.is_tensor(b):
        if not (torch.is_tensor(a) and torch.is_tensor(b)):
            return False
        return a.shape == b.shape and a.dtype == b.dtype and bool(torch.equal(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same_conditioning(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same_conditioning(x, y) for x, y in zip(a, b))
    try:
        return bool(a == b)
    except Exception:  # pragma: no cover - defensive
        return False
