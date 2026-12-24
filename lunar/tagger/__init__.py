"""The Tagger: booru tags and natural-language captions for a folder of images.

Three backends, none of which has anything to do with generation:

* **furry** -- JTP-3 Hydra (RedRocket), e621 tags
* **anime** -- PixAI Tagger v1.0, danbooru-style tags in six categories
* **caption** -- JoyCaption Beta One, a natural-language description

Everything in this package that touches torch is behind a lazy import, so the
server process can hold the schemas, the path maths and the tag operators
without ever loading a model. The model code itself lives in
:mod:`lunar.tagger.vendor` and is copied verbatim from the model repos.
"""

from __future__ import annotations
