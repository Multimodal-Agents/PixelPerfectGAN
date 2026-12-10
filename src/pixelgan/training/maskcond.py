"""Silhouette mask condition (SPADE-style). PPGAN_MASK=1 turns it on, PPGAN_MASK_DROP sets the per-sample
no-mask probability (default 0.3), PPGAN_MASK_ADH the mask-adherence loss weight (default 1).

G input is [B, H, W, 2] = [mask, present]; "no mask" is both channels zero, so G can tell it from an empty sprite.
"""
from __future__ import annotations

import io
import os

import numpy as np

FOLD = 913   # fold_in constant for mask dropout (condvec uses 911, palette swap 912)
BG = 40.0 / 127.5 - 1.0
BG_D = 30.0 / 127.5


def enabled() -> bool:
    return os.environ.get("PPGAN_MASK") == "1"


def drop_prob() -> float:
    return float(os.environ.get("PPGAN_MASK_DROP", "0.3"))


def adh_weight() -> float:
    return float(os.environ.get("PPGAN_MASK_ADH", "1"))


def mask_from_png(data: bytes, size: int, no_alpha: str = "luminance") -> np.ndarray:
    """[size, size] float32 0/1: alpha >= 128 when the PNG has real alpha, else luminance >= 128
    (no_alpha="luminance", a binary mask PNG) or more than 30 from the 40-grey bg (no_alpha="bg", a rendered sprite)."""
    from PIL import Image
    img = Image.open(io.BytesIO(data))
    if img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info):
        a = np.asarray(img.convert("RGBA"))[..., 3]
        if a.min() < 255:
            m = Image.fromarray(((a >= 128) * 255).astype(np.uint8))
            return (np.asarray(m.resize((size, size), Image.NEAREST)) > 0).astype(np.float32)
    if no_alpha == "bg":
        rgb = np.asarray(img.convert("RGB").resize((size, size), Image.NEAREST), np.float32)
        return (np.sqrt(((rgb - 40.0) ** 2).sum(-1)) > 30.0).astype(np.float32)
    lum = img.convert("L").resize((size, size), Image.NEAREST)
    return (np.asarray(lum) >= 128).astype(np.float32)


def with_presence(mask, keep=None):
    """[B, H, W] or [B, H, W, 1] mask -> [B, H, W, 2]; keep [B] (1 = mask given) zeroes both channels when 0."""
    import jax.numpy as jnp
    m = mask if mask.ndim == 4 else mask[..., None]
    m = m.astype(jnp.float32)
    x = jnp.concatenate([m, jnp.ones_like(m)], -1)
    return x if keep is None else x * keep.astype(jnp.float32)[:, None, None, None]


def dropout(mask, rng, p: float | None = None):
    """Real-batch mask -> G input with per-sample no-mask dropout. jax, inside jit; rng is already folded."""
    import jax
    p = drop_prob() if p is None else p
    if p <= 0:
        return with_presence(mask)
    return with_presence(mask, jax.random.bernoulli(rng, 1.0 - p, (mask.shape[0],)))


def fg_logits(images):
    """Generated foreground as a logit: alpha for RGBA, else distance from the 40-grey past 30 levels."""
    import jax.numpy as jnp
    if images.shape[-1] == 4:
        p = (images[..., 3] + 1.0) * 0.5
        return jnp.log(p + 1e-4) - jnp.log(1.0 - p + 1e-4)
    d = jnp.sqrt(jnp.sum((images[..., :3] - BG) ** 2, -1) + 1e-6)
    return (d - BG_D) * 10.0


def adherence(images, mask_in):
    """BCE (on logits, so a confidently wrong pixel still gets gradient) between generated foreground and the
    requested mask, rows with a mask only (0 when none)."""
    import jax
    import jax.numpy as jnp
    x, m, on = fg_logits(images), mask_in[..., 0], mask_in[:, 0, 0, 1]
    bce = (jax.nn.softplus(x) - m * x).mean((1, 2))
    return jnp.sum(bce * on) / (jnp.sum(on) + 1e-6)
