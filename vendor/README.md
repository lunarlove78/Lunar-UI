# vendor/

`comfyui/` is a pinned, headless subset of ComfyUI's engine. It is committed,
because users only ever run `RunLunarMaster.bat` and there is no vendoring step at
install time.

See **`VENDOR.md`** for the tag, the commit, the exact file set, the list of
local patches (currently none) and how to re-vendor.

`update_comfy.py` re-vendors a given tag reproducibly:

```
python vendor/update_comfy.py v0.37.1
python vendor/update_comfy.py v0.37.1 --check
```

`lunar/engine/` wraps this code; nothing outside `lunar/engine/` imports it
directly. Vendoring it is why Lunar is GPL-3.0.
