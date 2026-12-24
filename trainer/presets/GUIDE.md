# Choosing a training preset

Choose your model family and LoRA or Fine-tune, then choose a preset from the
Preset menu. The twelve Character / Subject, Style and Broad Dataset presets
are research-informed starting points, not measured winners on every dataset.
Their ranks, learning rates and epoch budgets are practical recommendations;
only a run on your data can establish which checkpoint gives the best result.

Existing 24GB / 32GB presets and imported Prodigy presets remain available.
The new presets preserve your selected model, VAE, Qwen3, adapter/tokenizer
paths, train folder, output name and sample prompts. They reset training
settings, including resume and network weights, for a fresh run. Give each
experiment a distinct output name to keep its checkpoints separate.

## The twelve presets

| Family | Training goal | Optimizer | Learning rate | Rank / alpha | Epoch budget |
| --- | --- | --- | --- | --- | --- |
| SDXL | LoRA Character / Subject | AdamW8bit | 0.0001 | 32 / 32 | 20 |
| SDXL | LoRA Style | AdamW8bit | 0.00005 | 64 / 64 | 30 |
| SDXL v-pred | LoRA Character / Subject | AdamW8bit | 0.0001 | 32 / 32 | 20 |
| SDXL v-pred | LoRA Style | AdamW8bit | 0.00005 | 64 / 64 | 30 |
| Anima | LoRA Character / Subject | AdamW8bit | 0.00002 | 32 / 32 | 20 |
| Anima | LoRA Style | AdamW8bit | 0.00001 | 64 / 64 | 30 |
| SDXL | Fine-tune Style | Adafactor | 0.000005 | Not applicable | 10 |
| SDXL | Fine-tune Broad Dataset | Adafactor | 0.00001 | Not applicable | 5 |
| SDXL v-pred | Fine-tune Style | Adafactor | 0.000005 | Not applicable | 10 |
| SDXL v-pred | Fine-tune Broad Dataset | Adafactor | 0.00001 | Not applicable | 5 |
| Anima | Fine-tune Style | AdamW8bit | 0.000002 | Not applicable | 10 |
| Anima | Fine-tune Broad Dataset | AdamW8bit | 0.000005 | Not applicable | 5 |

Character / Subject targets one identity, object or tightly defined concept.
Start with roughly 20–100 clean, varied images with accurate captions. Include
different angles, poses, backgrounds and lighting instead of near duplicates.

Style targets a consistent visual treatment across varied subjects. Start with
roughly 100–500 curated images. The higher rank offers additional capacity and
the lower learning rate makes adaptation more gradual. Those ranges and rank
choices are heuristics, not requirements from the model developers.

Fine-tune Style is for a larger curated collection when the whole model should
adopt the style. Broad Dataset is for diverse captioned datasets, generally
thousands of images or more. Its higher learning rate and shorter epoch budget
are a starting tradeoff for larger datasets. A full fine-tune can reduce the
base model's diversity; check unrelated prompts as well as training subjects.

## Shared settings and memory

All twelve start at 1024×1024 with aspect-ratio buckets, no image upscaling,
batch size 1, gradient accumulation 1, bf16 mixed precision, gradient
checkpointing, and latent/text output caching to disk. GPU support for bf16 is
required. Full bf16 weights/gradients are disabled to retain fp32 trainable
weights and gradients. These presets prioritize a conservative numerical
setup over maximum batch size; they are not a guarantee of fitting any GPU.

The intended starting machine is a modern 32GB GPU. Full fine-tunes use more
VRAM and host RAM than LoRAs. SDXL fine-tunes use fixed-rate Adafactor and
fused backward, which requires gradient accumulation 1. Anima uses 16-block
swapping and requires sufficient host RAM; moving blocks can reduce throughput.
Use the existing 24GB memory presets when necessary, or apply their memory
settings manually. Loading another preset replaces the quality preset's
training settings rather than merging them.

Text encoders are frozen. With text output caching, caption shuffling and
caption/tag dropout must stay disabled. Image random cropping and flipping are
also disabled in these presets. If you need augmentation or text encoder
training, disable the corresponding caching first and review memory usage.
AdamW8bit requires bitsandbytes, installed by LunarTrain's normal installer.

SDXL presets use Min-SNR gamma 5 as an optional training heuristic. SDXL v-pred
presets enable v-prediction and zero terminal SNR. Use a checkpoint trained with
those settings; if your v-pred checkpoint uses a different noise schedule,
match it explicitly. An epsilon-prediction SDXL checkpoint belongs in SDXL mode.

For Anima, train against Anima-Base. The Qwen3 encoder and LLM adapter remain
frozen: LoRA adapter training is off, and adapter learning rate is explicitly
zero. The timestep sampler is sigmoid with flow shift 1 and no extra loss
weighting. The rank-32 character preset follows CircleStone's suggested
2e-5 learning rate. Rank-64 style and full fine-tune rates are conservative
extensions of that guidance, not developer-published optimal values.

## Duration depends on your dataset

The epoch budgets above are initial limits, not a target that every run must
reach. An epoch includes every dataset folder's repeats. For one GPU, estimate:

```
repeated images = sum(images in each folder × its repeat count)
optimizer updates per epoch ≈ repeated images / (batch size × accumulation)
total updates ≈ updates per epoch × epochs
```

Buckets and partial batches make the exact counts differ; use LunarTrain's
Dataset preview to inspect the actual step estimate. For example, 50 images in
`2_character` give roughly 100 updates per epoch at batch size 1. Twenty epochs
give roughly 2,000 updates. Moving the same images into `10_character` gives
roughly 10,000 updates across twenty epochs, a very different amount of training.
Repeats come from folder names, not the preset's fallback repeat field.

Start with `1_` folders, inspect the step estimate and adjust the epoch budget
for the collection. If you switch to Max train steps, clear Max train epochs;
only one stopping limit may be set. Changing batch size or accumulation changes
the number of optimizer updates, so reassess duration and learning rate too.

## Select a checkpoint by its images

The presets save a checkpoint and request sample images every epoch. Samples
require your own nonempty Sample prompts; no preset invents a subject or trigger
word for you. Use stable prompts and seeds, including a training subject,
unseen compositions, and unrelated subjects. The sample prompt syntax is
documented in [sd-scripts](https://github.com/kohya-ss/sd-scripts/blob/main/docs/train_network.md).

Open the Loss / epoch graph and select dots to compare each checkpoint with its
samples. Lower loss alone does not establish better image quality. Prefer the
earliest checkpoint that captures the identity or style while preserving prompt
following and variety. If later samples become rigid, distorted or copy the
training backgrounds, choose an earlier checkpoint and reduce duration or
learning rate for the next experiment. If results remain weak, check captions
and dataset coverage before increasing rank or duration. Keep a few images and
prompts out of training for an independent comparison.

## Sources and limits of the recommendations

Reviewed October 10, 2026, against the sd-scripts version bundled with this
checkout and current primary documentation:

- [sd-scripts SDXL LoRA guide](https://github.com/kohya-ss/sd-scripts/blob/main/docs/sdxl_train_network.md): model-specific flags, learning-rate examples and caching restrictions.
- [sd-scripts SDXL training guide](https://github.com/kohya-ss/sd-scripts/blob/main/docs/train_SDXL-en.md): frozen encoders, caching, Adafactor and full-bf16 tradeoffs.
- [sd-scripts fine-tuning guide](https://github.com/kohya-ss/sd-scripts/blob/main/docs/fine_tune.md): full-model training and optimizer configuration.
- [sd-scripts Anima LoRA guide](https://github.com/kohya-ss/sd-scripts/blob/main/docs/anima_train_network.md): flow sampling, caching, network scaling and memory options.
- [CircleStone's Anima model card](https://huggingface.co/circlestone-labs/Anima/blob/main/README.md): train on Anima-Base, avoid training the LLM adapter, and start a rank-32 LoRA near 2e-5.

Schema, configuration generation, trainer argument parsing and preset loading
can be tested without a GPU training run. Image quality and peak memory remain
dataset- and hardware-dependent; these presets have not been benchmarked in a
complete training sweep on your data.
