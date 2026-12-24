"""Training-free SDXL reference attention. All state belongs to one sampler call."""
import numpy as np
import torch
from PIL import Image, ImageOps


def match_stats(x, source, dims):
    std, mean = torch.std_mean(x.float(), dim=dims, correction=0, keepdim=True)
    target_std, target_mean = torch.std_mean(source.float(), dim=dims, correction=0, keepdim=True)
    gain = (target_std / std.clamp_min(1e-5)).clamp(.6, 1.6)
    return ((x.float() - mean) * gain + target_mean).to(x.dtype)


def attach(model, loaded, request, sigmas):
    from .pipeline import _as_pil, _vae_pass
    if loaded.arch.name != "sdxl":
        raise ValueError("Character reference requires an SDXL base checkpoint.")
    image = ImageOps.exif_transpose(_as_pil(request.reference_image)).convert("RGBA")
    bounds = image.getbbox()
    if not bounds:
        raise ValueError("The character reference is fully transparent.")
    locked = request.reference_detail and request.reference_box
    if not locked:
        image = image.crop(bounds)
    scale = min(896 / max(image.size), 704 / min(image.size))
    size = tuple(max(64, round(n * scale / 64) * 64) for n in image.size)
    if locked:
        scale = min(1., 1024 / max(request.width, request.height))
        scale = min(scale * request.width / image.width, scale * request.height / image.height)
        size = tuple(max(8, round(n * scale / 8) * 8) for n in image.size)
    image = image.resize(size, Image.Resampling.LANCZOS)
    if locked:
        image = isolate_subject(image)
    rgb = Image.new("RGB", size, "#eeeeee" if locked else "#808080")
    rgb.paste(image, mask=image.getchannel("A"))
    pixels = torch.from_numpy(np.asarray(rgb, dtype=np.float32) / 255)[None]
    latent = model.model.process_latent_in(_vae_pass(loaded.vae, pixels, "encode", "reference"))
    patched = model.clone()
    adapter = Reference(latent, request, sigmas)
    if locked:
        adapter.detail = detail_mask(image, request.reference_box, latent) * request.reference_detail
    adapter.previous = patched.model_options.get("model_function_wrapper")
    patched.set_model_unet_function_wrapper(adapter.run)
    # Coarse decoder blocks carry semantic features. The finer blocks carry
    # local texture. Leave the bottleneck and text attention intact.
    for block in range(6):
        for depth in ((0, 2, 4, 6, 8, 9) if block < 3 else (0, 1)):
            patched.set_model_attn1_replace(adapter.attend, "output", block, depth)
    for block in (4, 5, 7, 8):
        patched.set_model_attn1_replace(adapter.attend, "input", block, 0)
    return patched


def isolate_subject(image):
    from scipy.ndimage import binary_propagation
    rgba = np.asarray(image)
    mask = rgba[..., 3].astype(np.float32) / 255
    rgb = rgba[..., :3].astype(np.int16)
    corners = rgb[[0, 0, -1, -1], [0, -1, 0, -1]]
    # Exclude a plain background connected to the border, keeping enclosed lines.
    if mask.min() == 1 and np.ptp(corners, axis=0).max() < 12:
        similar = np.abs(rgb - corners[0]).max(axis=-1) < 25
        border = np.zeros_like(similar)
        border[[0, -1], :] = True
        border[:, [0, -1]] = True
        mask[binary_propagation(border & similar, mask=similar)] = 0
        if mask.mean() > .03:
            image.putalpha(Image.fromarray((mask * 255).astype(np.uint8)))
    return image


def detail_mask(image, box, latent):
    from scipy.ndimage import gaussian_filter
    mask = np.asarray(image.getchannel("A"), dtype=np.float32) / 255
    x0, y0, x1, y1 = box
    h, w = mask.shape
    region = np.zeros_like(mask)
    region[round(y0*h):round(y1*h), round(x0*w):round(x1*w)] = 1
    mask *= gaussian_filter(region, max(1, min(w, h)*.018))
    mask = gaussian_filter(mask, 4)
    return torch.nn.functional.interpolate(torch.from_numpy(mask)[None, None], latent.shape[-2:], mode="area")


class Reference:
    def __init__(self, latent, request, sigmas):
        self.latent = latent
        self.detail = None
        self.follow = request.reference_follow
        self.noise = torch.randn(latent.shape, generator=torch.Generator().manual_seed(917))
        self.character = request.reference_character
        self.style = request.reference_style
        self.color = request.reference_color
        self.start = request.reference_start
        self.layout = request.reference_layout
        self.schedule = sigmas[:-1].float().cpu()
        self.bank = {}
        self.writing = False
        self.previous = None

    def run(self, fn, args):
        def call(a):
            if self.previous:
                return self.previous(fn, a)
            return fn(a["input"], a["timestep"], **a["c"])

        groups = args["cond_or_uncond"]
        x, t = args["input"], args["timestep"]
        sigma = t[0].item()
        step = (self.schedule - sigma).abs().argmin().item()
        progress = step / max(1, len(self.schedule) - 1)
        if progress < self.start:
            return call(args)
        self.ramp = min(1., (progress - self.start + .04) / .16)
        self.spatial = self.layout * max(0., min(1., (.48 - progress) / .24))
        self.transfer = (min(1., max(0., (progress - .12) / .22))
                         if self.follow and self.detail is not None else 0.)
        self.target_size = x.shape[-2:]
        batch = len(x) // len(groups)
        # Share most of the effect across CFG branches to avoid amplifying
        # the image signal by the full guidance scale.
        self.weights = x.new_tensor([1. if g == 0 else .80 for g in groups])
        self.weights = self.weights.repeat_interleave(batch).view(-1, 1, 1)
        ref = self.latent.to(x)
        try:
            if self.character or self.style or self.spatial or self.transfer:
                row = groups.index(0) * batch if 0 in groups else 0
                c = {k: v[row:row+1] if torch.is_tensor(v) and v.ndim and len(v) == len(x)
                     else v for k, v in args["c"].items()}
                # Limit corruption so identifying details survive early steps.
                rt = t[:1].clamp(max=.75)
                c["transformer_options"] = dict(c["transformer_options"],
                                                cond_or_uncond=[0], sigmas=rt)
                self.writing = True
                call(dict(args, input=ref + self.noise.to(x) * rt, timestep=rt,
                          c=c, cond_or_uncond=[0]))
                self.writing = False
            result = call(args)
            if self.color and sigma < 1:
                result = result.lerp(match_stats(result, ref, (2, 3)),
                                     self.color * (1 - sigma) * self.ramp)
            if self.detail is not None and not self.follow:
                import torch.nn.functional as F
                th, tw = self.target_size
                h, width = ref.shape[-2:]
                scale = min(th / h, tw / width)
                rh, rw = max(1, round(h * scale)), max(1, round(width * scale))
                left, top = (tw - rw) // 2, (th - rh) // 2
                pad = (left, tw - rw - left, top, th - rh - top)
                def fit(tensor):
                    return F.pad(F.interpolate(tensor.to(result), (rh, rw), mode="bilinear", align_corners=False), pad)
                detail, anchor = fit(self.detail), fit(ref)
                result = result.lerp(anchor, detail * min(1., .6 + progress * 2))
            return result
        finally:
            self.writing = False
            self.bank.clear()

    def attend(self, q, k, v, options):
        from comfy.ldm.modules.attention import optimized_attention
        heads = options["n_heads"]
        key = (options["block"], options["block_index"])
        out = optimized_attention(q, k, v, heads)
        if self.writing:
            self.bank[key] = (k, v, out, q if self.transfer else None)
        elif key in self.bank:
            rk, rv, features, rq = self.bank[key]
            encoder = options["block"][0] == "input"
            coarse = options["block"][1] < 3
            w = self.weights.to(out) * self.ramp
            if self.character:
                # Independent softmax over reference tokens avoids a size bias
                # when the two aspect ratios or token counts differ.
                other = optimized_attention(q, rk.expand(len(q), -1, -1).contiguous(),
                                            rv.expand(len(q), -1, -1).contiguous(), heads)
                out = out.lerp(other, w * self.character * (.24 if encoder else .58 if coarse else .42))
            if self.transfer and not encoder:
                # Match target queries against all source positions, so background
                # and unselected parts compete with the chosen detail region.
                import torch.nn.functional as F
                stride = 4 if coarse else 2
                size = tuple((n + stride - 1) // stride for n in self.latent.shape[-2:])
                mask = F.interpolate(self.detail, size, mode="area").flatten(2).to(q)
                keys = F.normalize(rq, dim=-1).transpose(1, 2)
                parts = []
                for query, current in zip(q.split(512, 1), out.split(512, 1)):
                    scores = F.normalize(query, dim=-1) @ keys
                    affinity = (scores * 32).softmax(-1) * mask
                    residual = affinity @ features - affinity.sum(-1, keepdim=True) * current
                    parts.append(residual)
                out = out + torch.cat(parts, dim=1) * w * self.transfer * (.21 if coarse else .48)
            if self.spatial and coarse and not encoder:
                # Decoder features at 1/32 image scale. Fit by relative position.
                import torch.nn.functional as F
                h, width = self.latent.shape[-2:]
                th, tw = self.target_size
                target_size = ((th + 3) // 4, (tw + 3) // 4)
                # A boxed reference keeps its own shape, in steps of 8 pixels, so a
                # side need not divide by 4. The UNet rounds up when it halves.
                aligned = features.transpose(1, 2).reshape(1, -1, (h + 3) // 4, (width + 3) // 4)
                aligned = F.interpolate(aligned.float(), size=target_size, mode="bilinear", align_corners=False)
                aligned = aligned.flatten(2).transpose(1, 2).to(out)
                if aligned.shape[1:] == out.shape[1:]:
                    out = out.lerp(aligned, self.spatial * .38)
            if self.style and not encoder:
                out = out.lerp(match_stats(out, features, (1,)),
                               w * self.style * (.18 if coarse else .52))
        return out
