"""PixAI Tagger v1.0 model code, from ``pixai-labs/pixai-tagger-v1.0``.

``tagger_pipeline.py`` is the upstream file, unedited. Lunar uses
``ViTDetClsConfig``, ``ViTDetCls`` and ``rescale_pad`` from it and does its own
thresholding; the ``TaggerPipeline`` and ``RescalePadProcessor`` classes are
transformers plumbing Lunar does not need.

See ``VENDOR.md``.
"""

from __future__ import annotations
