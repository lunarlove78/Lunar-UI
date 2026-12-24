"""The caption backend: JoyCaption Beta One.

A LLaVA-architecture vision-language model, driven through transformers' own
``LlavaForConditionalGeneration`` and ``AutoProcessor`` -- standard classes, no
remote code. The prompt tables below are the model's published ones: the
caption type picks a template, the length picks which of its three variants,
and the extra options are appended verbatim.

This is by far the heaviest backend (~17 GB of weights, bf16 on the card), so
:mod:`lunar.tagger.registry` unloads the SDXL checkpoint before it is loaded.
"""

from __future__ import annotations

from typing import Any, Callable

from ..core.log import get_logger
from . import store
from .base import TagResult
from .schemas import CaptionConfig

log = get_logger(__name__)

MODEL_ID = "fancyfeast/llama-joycaption-beta-one-hf-llava"

#: caption type -> (any length, a word count, a named length)
CAPTION_TYPES: dict[str, list[str]] = {
    "Descriptive": [
        "Write a detailed description for this image.",
        "Write a detailed description for this image in {word_count} words or less.",
        "Write a {length} detailed description for this image.",
    ],
    "Descriptive (Casual)": [
        "Write a descriptive caption for this image in a casual tone.",
        "Write a descriptive caption for this image in a casual tone within {word_count} words.",
        "Write a {length} descriptive caption for this image in a casual tone.",
    ],
    "Straightforward": [
        "Write a straightforward caption for this image. Begin with the main subject and medium. Mention pivotal elements—people, objects, scenery—using confident, definite language. Focus on concrete details like color, shape, texture, and spatial relationships. Show how elements interact. Omit mood and speculative wording. If text is present, quote it exactly. Note any watermarks, signatures, or compression artifacts. Never mention what's absent, resolution, or unobservable details. Vary your sentence structure and keep the description concise, without starting with \"This image is…\" or similar phrasing.",
        "Write a straightforward caption for this image within {word_count} words. Begin with the main subject and medium. Mention pivotal elements—people, objects, scenery—using confident, definite language. Focus on concrete details like color, shape, texture, and spatial relationships. Show how elements interact. Omit mood and speculative wording. If text is present, quote it exactly. Note any watermarks, signatures, or compression artifacts. Never mention what's absent, resolution, or unobservable details. Vary your sentence structure and keep the description concise, without starting with \"This image is…\" or similar phrasing.",
        "Write a {length} straightforward caption for this image. Begin with the main subject and medium. Mention pivotal elements—people, objects, scenery—using confident, definite language. Focus on concrete details like color, shape, texture, and spatial relationships. Show how elements interact. Omit mood and speculative wording. If text is present, quote it exactly. Note any watermarks, signatures, or compression artifacts. Never mention what's absent, resolution, or unobservable details. Vary your sentence structure and keep the description concise, without starting with \"This image is…\" or similar phrasing.",
    ],
    "Stable Diffusion Prompt": [
        "Output a stable diffusion prompt that is indistinguishable from a real stable diffusion prompt.",
        "Output a stable diffusion prompt that is indistinguishable from a real stable diffusion prompt. {word_count} words or less.",
        "Output a {length} stable diffusion prompt that is indistinguishable from a real stable diffusion prompt.",
    ],
    "MidJourney": [
        "Write a MidJourney prompt for this image.",
        "Write a MidJourney prompt for this image within {word_count} words.",
        "Write a {length} MidJourney prompt for this image.",
    ],
    "Danbooru tag list": [
        "Generate only comma-separated Danbooru tags (lowercase_underscores). Strict order: `artist:`, `copyright:`, `character:`, `meta:`, then general tags. Include counts (1girl), appearance, clothing, accessories, pose, expression, actions, background. Use precise Danbooru syntax. No extra text.",
        "Generate only comma-separated Danbooru tags (lowercase_underscores). Strict order: `artist:`, `copyright:`, `character:`, `meta:`, then general tags. Include counts (1girl), appearance, clothing, accessories, pose, expression, actions, background. Use precise Danbooru syntax. No extra text. {word_count} words or less.",
        "Generate only comma-separated Danbooru tags (lowercase_underscores). Strict order: `artist:`, `copyright:`, `character:`, `meta:`, then general tags. Include counts (1girl), appearance, clothing, accessories, pose, expression, actions, background. Use precise Danbooru syntax. No extra text. {length} length.",
    ],
    "e621 tag list": [
        "Write a comma-separated list of e621 tags in alphabetical order for this image. Start with the artist, copyright, character, species, meta, and lore tags (if any), prefixed by 'artist:', 'copyright:', 'character:', 'species:', 'meta:', and 'lore:'. Then all the general tags.",
        "Write a comma-separated list of e621 tags in alphabetical order for this image. Start with the artist, copyright, character, species, meta, and lore tags (if any), prefixed by 'artist:', 'copyright:', 'character:', 'species:', 'meta:', and 'lore:'. Then all the general tags. Keep it under {word_count} words.",
        "Write a {length} comma-separated list of e621 tags in alphabetical order for this image. Start with the artist, copyright, character, species, meta, and lore tags (if any), prefixed by 'artist:', 'copyright:', 'character:', 'species:', 'meta:', and 'lore:'. Then all the general tags.",
    ],
    "Rule34 tag list": [
        "Write a comma-separated list of rule34 tags in alphabetical order for this image. Start with the artist, copyright, character, and meta tags (if any), prefixed by 'artist:', 'copyright:', 'character:', and 'meta:'. Then all the general tags.",
        "Write a comma-separated list of rule34 tags in alphabetical order for this image. Start with the artist, copyright, character, and meta tags (if any), prefixed by 'artist:', 'copyright:', 'character:', and 'meta:'. Then all the general tags. Keep it under {word_count} words.",
        "Write a {length} comma-separated list of rule34 tags in alphabetical order for this image. Start with the artist, copyright, character, and meta tags (if any), prefixed by 'artist:', 'copyright:', 'character:', and 'meta:'. Then all the general tags.",
    ],
    "Booru-like tag list": [
        "Write a list of Booru-like tags for this image.",
        "Write a list of Booru-like tags for this image within {word_count} words.",
        "Write a {length} list of Booru-like tags for this image.",
    ],
    "Art Critic": [
        "Analyze this image like an art critic would with information about its composition, style, symbolism, the use of color, light, any artistic movement it might belong to, etc.",
        "Analyze this image like an art critic would with information about its composition, style, symbolism, the use of color, light, any artistic movement it might belong to, etc. Keep it within {word_count} words.",
        "Analyze this image like an art critic would with information about its composition, style, symbolism, the use of color, light, any artistic movement it might belong to, etc. Keep it {length}.",
    ],
    "Product Listing": [
        "Write a caption for this image as though it were a product listing.",
        "Write a caption for this image as though it were a product listing. Keep it under {word_count} words.",
        "Write a {length} caption for this image as though it were a product listing.",
    ],
    "Social Media Post": [
        "Write a caption for this image as if it were being used for a social media post.",
        "Write a caption for this image as if it were being used for a social media post. Limit the caption to {word_count} words.",
        "Write a {length} caption for this image as if it were being used for a social media post.",
    ],
}

#: the one extra option that reads the name field
NAME_OPTION = (
    "If there is a person/character in the image you must refer to them as {name}."
)

EXTRA_OPTIONS: tuple[str, ...] = (
    NAME_OPTION,
    "Do NOT include information about people/characters that cannot be changed (like ethnicity, gender, etc), but do still include changeable attributes (like hair style).",
    "Include information about lighting.",
    "Include information about camera angle.",
    "Include information about whether there is a watermark or not.",
    "Include information about whether there are JPEG artifacts or not.",
    "If it is a photo you MUST include information about what camera was likely used and details such as aperture, shutter speed, ISO, etc.",
    "Do NOT include anything sexual; keep it PG.",
    "Do NOT mention the image's resolution.",
    "You MUST include information about the subjective aesthetic quality of the image from low to very high.",
    "Include information on the image's composition style, such as leading lines, rule of thirds, or symmetry.",
    "Do NOT mention any text that is in the image.",
    "Specify the depth of field and whether the background is in focus or blurred.",
    "If applicable, mention the likely use of artificial or natural lighting sources.",
    "Do NOT use any ambiguous language.",
    "Include whether the image is sfw, suggestive, or nsfw.",
    "ONLY describe the most important elements of the image.",
    "If it is a work of art, do not include the artist's name or the title of the work.",
    "Identify the image orientation (portrait, landscape, or square) and aspect ratio if obvious.",
    'Use vulgar slang and profanity, such as (but not limited to) "fucking," "slut," "cock," etc.',
    "Do NOT use polite euphemisms—lean into blunt, casual phrasing.",
    "Include information about the ages of any people/characters when applicable.",
    "Mention whether the image depicts an extreme close-up, close-up, medium close-up, medium shot, cowboy shot, medium wide shot, wide shot, or extreme wide shot.",
    "Do not mention the mood/feeling/etc of the image.",
    "Explicitly specify the vantage height (eye-level, low-angle worm's-eye, bird's-eye, drone, rooftop, etc.).",
    "If there is a watermark, you must mention it.",
    'Your response will be used by a text-to-image model, so avoid useless meta phrases like "This image shows…", "You are looking at...", etc.',
)

#: the named lengths, then every word count the model was tuned for
CAPTION_LENGTHS: tuple[str, ...] = (
    "any",
    "very short",
    "short",
    "medium-length",
    "long",
    "very long",
) + tuple(str(n) for n in range(20, 261, 10))


def build_prompt(
    caption_type: str,
    caption_length: str,
    extra_options: list[str],
    name_input: str,
) -> str:
    """The user turn JoyCaption is given, from the tables above."""
    templates = CAPTION_TYPES.get(caption_type)
    if templates is None:
        raise ValueError(f"no caption type called {caption_type!r}")

    if caption_length == "any":
        index = 0
    elif caption_length.isdigit():
        index = 1
    else:
        index = 2

    prompt = templates[index]
    if extra_options:
        prompt += " " + " ".join(extra_options)

    return prompt.format(
        name=name_input or "{NAME}",
        length=caption_length,
        word_count=caption_length,
    )


class JoyCaptionBackend:
    def __init__(self, config: CaptionConfig, device: str = "cuda") -> None:
        self.config = config
        self.device = device
        self._model: Any = None
        self._processor: Any = None

    # -- lifecycle ---------------------------------------------------------
    def load(self, log_fn: Callable[[str], None] | None = None) -> None:
        if self._model is not None:
            return
        say = log_fn or (lambda message: log.info("%s", message))

        folder = store.ensure("caption", log_fn)
        say(f"[caption] loading JoyCaption Beta One onto {self.device} ...")

        import torch  # noqa: PLC0415 - lazy
        from transformers import (  # noqa: PLC0415
            AutoProcessor,
            LlavaForConditionalGeneration,
        )

        self._processor = AutoProcessor.from_pretrained(str(folder))
        self._model = LlavaForConditionalGeneration.from_pretrained(
            str(folder),
            dtype=torch.bfloat16 if self.device != "cpu" else torch.float32,
            device_map=self.device if self.device != "cpu" else None,
        )
        self._model.eval()
        say("[caption] ready")

    def unload(self) -> None:
        self._model = None
        self._processor = None

    # -- inference ---------------------------------------------------------
    def tag_one(self, image) -> TagResult:
        if self._model is None:
            raise RuntimeError("the caption backend was not loaded")

        import torch  # noqa: PLC0415

        prompt = build_prompt(
            self.config.caption_type,
            self.config.caption_length,
            list(self.config.extra_options),
            self.config.name_input,
        )
        conversation = [
            {"role": "system", "content": self.config.system_prompt},
            {"role": "user", "content": prompt},
        ]
        text = self._processor.apply_chat_template(
            conversation, tokenize=False, add_generation_prompt=True
        )

        if image.mode != "RGB":
            image = image.convert("RGB")
        inputs = self._processor(text=[text], images=[image], return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        if "pixel_values" in inputs and self.device != "cpu":
            inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)

        greedy = bool(self.config.greedy)
        with torch.no_grad():
            generated = self._model.generate(
                **inputs,
                max_new_tokens=int(self.config.max_new_tokens),
                do_sample=not greedy,
                temperature=None if greedy else float(self.config.temperature),
                top_p=None if greedy else float(self.config.top_p),
                suppress_tokens=None,
            )[0]

        generated = generated[inputs["input_ids"].shape[1] :]
        caption = self._processor.tokenizer.decode(
            generated, skip_special_tokens=True, clean_up_tokenization_spaces=False
        ).strip()
        return TagResult(caption=caption)


def options_payload() -> dict[str, Any]:
    """What the UI needs to build the caption controls."""
    return {
        "model_id": MODEL_ID,
        "types": list(CAPTION_TYPES),
        "lengths": list(CAPTION_LENGTHS),
        "extra_options": list(EXTRA_OPTIONS),
        "name_option": NAME_OPTION,
    }
