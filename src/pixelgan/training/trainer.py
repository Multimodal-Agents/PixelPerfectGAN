"""
PixelGAN Training Loop.

Full GAN training with:
  - Non-saturating logistic loss (StyleGAN2 style)
  - R1 gradient penalty for discriminator
  - Path length regularization for generator
  - Generator EMA (exponential moving average)
  - ADA (Adaptive Discriminator Augmentation) for small datasets
  - Three training modes: seed2img, text2img, img2img
  - JIT-compiled training step for maximum speed

JAX training state management:
  - Two separate TrainState objects (Generator, Discriminator)
  - Pure functional updates (no mutable state during training)
  - Explicit PRNG key threading
  - orbax-checkpoint for saving/loading

Performance design:
  - Full JIT on train_step_g and train_step_d
  - scan over gradient accumulation steps
  - No Python loops in the hot path
"""

from __future__ import annotations

import math
import os
import time
from functools import partial
from pathlib import Path
from typing import Optional, Callable

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import struct
from flax.training import train_state
from flax import traverse_util

from ..models.generator import PixelArtGenerator, make_generator
from . import condvec
from ..models.discriminator import PixelArtDiscriminator, make_discriminator
from ..models.palette_head import (
    PaletteLookup, palette_lookup, get_palette_temperature,
    decode_to_indices, indices_to_rgb_numpy, shade_rank_rgb, blind_palette_colours,
)
from ..training.losses import (
    generator_loss, discriminator_loss,
    compute_g_loss, compute_d_loss,
)
from ..utils.config import PixelGANConfig, TrainingConfig


# ---------------------------------------------------------------------------
# Custom TrainState with EMA support
# ---------------------------------------------------------------------------

class GANTrainState(train_state.TrainState):
    """Extended train state with EMA parameters and extra state."""
    ema_params: dict  # Generator EMA parameters
    ema_vars: dict   # Mutable 'ema' collection (e.g. w_avg for truncation trick)


# ---------------------------------------------------------------------------
# ADA (Adaptive Discriminator Augmentation) — simple version
# ---------------------------------------------------------------------------

def palette_adherence(rgb, cond, layout):
    """Mean over sprite pixels of the squared [-1,1] distance to the nearest requested palette colour; rows with
    the palette slot dropped (or no palette slot) count 0. bg = within 30 of the 40-grey."""
    lay, flag0, _ = layout
    hit = [(a, i) for i, (s, a, _, _) in enumerate(lay) if s == "palette"]
    if not hit:
        return jnp.zeros(())
    a, i = hit[0]
    q = cond[:, a:a + 24].reshape(-1, 1, 1, 8, 3)
    qm = cond[:, a + 24:a + 32].reshape(-1, 1, 1, 8)
    d = jnp.where(qm > 0, jnp.sum((rgb[..., None, :] - q) ** 2, -1), 1e3).min(-1)
    fg = jax.lax.stop_gradient((jnp.sqrt(jnp.sum((rgb - (40.0 / 127.5 - 1.0)) ** 2, -1)) > 30.0 / 127.5).astype(rgb.dtype))
    per = jnp.sum(d * fg, (1, 2)) / (jnp.sum(fg, (1, 2)) + 1.0)
    on = cond[:, flag0 + i]
    return jnp.sum(per * on) / (jnp.sum(on) + 1e-6)


LOGIT_MODES = ("palette_indexed", "shade_rank")


def _pal_swap_frac(output_mode="rgb"):
    """PPGAN_PAL_SWAP, only with PPGAN_PAL_ADH on: swapped rows without the adherence loss teach G to ignore the palette.
    shade_rank needs no adherence loss (its colours are the palette by construction)."""
    on = output_mode == "shade_rank" or float(os.environ.get("PPGAN_PAL_ADH", "0")) > 0
    return float(os.environ.get("PPGAN_PAL_SWAP", "0")) if on else 0.0


def palette_swap(cond, layout, frac, rng):
    """G-step decorrelation: give `frac` of the rows (palette slot kept) another row's palette. Returns the
    condition for G and the one for D, which has the palette slot dropped on swapped rows, so D judges realism
    for the rest of the row and the adherence loss alone ties the colours to the swapped palette."""
    lay, flag0, _ = layout
    hit = [(a, b, i) for i, (s, a, b, _) in enumerate(lay) if s == "palette"]
    if frac <= 0 or not hit:
        return cond, cond
    a, b, i = hit[0]
    r1, r2 = jax.random.split(rng)
    donor = cond[jax.random.permutation(r1, cond.shape[0])]
    sw = (jax.random.bernoulli(r2, frac, (cond.shape[0],)) & (cond[:, flag0 + i] > 0) & (donor[:, flag0 + i] > 0))[:, None]
    g_cond = cond.at[:, a:b].set(jnp.where(sw, donor[:, a:b], cond[:, a:b]))
    keep = jnp.ones(cond.shape[1]).at[a:b].set(0).at[flag0 + i].set(0)
    return g_cond, jnp.where(sw, cond * keep, cond)


def _snap_st(images):
    """Straight-through palette snap for RGB fakes: nearest palette colour forward, identity gradient."""
    path = os.environ.get("PPGAN_SNAP_PALETTE")
    if not path:
        return images
    import json as _json
    pal = jnp.asarray(_json.load(open(path)), jnp.float32) / 127.5 - 1.0  # [N,3] uint8 -> [-1,1]
    rgb = images[..., :3]
    d = jnp.sum((rgb[..., None, :] - pal) ** 2, -1)
    snapped = pal[jnp.argmin(d, -1)]
    out = rgb + jax.lax.stop_gradient(snapped - rgb)
    return out if images.shape[-1] == 3 else jnp.concatenate([out, images[..., 3:]], -1)


def _dc(generator, condition):
    """One-hot class labels (or the condition vector) for the projection discriminator (None when unconditional)."""
    if condition is not None and getattr(generator, "cond_type", "none") == "vector":
        if generator.output_mode == "shade_rank" and generator.shade_palblind:
            condition = blind_palette_colours(condition, generator.cond_layout)
        return condition * float(os.environ.get("PPGAN_DPROJ", "1"))
    if condition is None or getattr(generator, "cond_type", "none") != "class":
        return None
    if condition.ndim == 2:
        return jnp.concatenate([jax.nn.one_hot(condition[:, 0], generator.num_classes),
                                jax.nn.one_hot(condition[:, 1], int(os.environ.get("PPGAN_COND2", "1")))], -1)
    # PPGAN_DPROJ scales the projection term (one-hot is linear in it), e.g. 0.5 halves D's label pull.
    return jax.nn.one_hot(condition, generator.num_classes) * float(os.environ.get("PPGAN_DPROJ", "1"))


def ada_augment(
    images: jnp.ndarray,    # [B, H, W, C]
    p: float,               # augmentation probability [0, 1]
    rng: jax.random.KeyArray,
) -> jnp.ndarray:
    """
    Apply random augmentations to images with probability p.

    For pixel art we use only pixel-exact transforms:
      - Horizontal flip
      - 90°/180°/270° rotations (with hflip this covers all 8 dihedral symmetries)

    We intentionally AVOID:
      - Colour jitter (pushes pixels off the palette, and touched alpha in RGBA)
      - Blurring (destroys pixel art crispness)
      - Translation (affects pixel-perfect alignment)
      - Scaling (would need resize)

    Args:
        images: [B, H, W, C] float32 in [-1, 1]
        p: Probability of applying each augmentation
        rng: PRNG key

    Returns:
        Augmented images [B, H, W, C]
    """
    rng1, rng2, rng3 = jax.random.split(rng, 3)
    B = images.shape[0]

    do_hflip = jax.random.uniform(rng1, (B,)) < p
    images = jnp.where(do_hflip[:, None, None, None], images[:, :, ::-1, :], images)

    # Random multiple of 90 degrees (applied with prob p). Pure index permutations:
    # every output pixel is an input pixel, so the palette and pixel grid survive.
    do_rot = jax.random.uniform(rng2, (B,)) < p
    k = jnp.where(do_rot, jax.random.randint(rng3, (B,), 1, 4), 0)
    rots = jnp.stack([jnp.rot90(images, r, axes=(1, 2)) for r in range(4)])  # [4,B,H,W,C]
    images = rots[k, jnp.arange(B)]

    # Experiment: DiffAugment-style translation + cutout, always on, pixel-exact
    # (integer roll; cutout fills with the rendered background colour (40,40,40)).
    if os.environ.get("PPGAN_DIFFAUG") == "1":
        H, W = images.shape[1], images.shape[2]
        r4, r5, r6 = jax.random.split(jax.random.fold_in(rng, 11), 3)
        m = max(1, H // 8)
        sh = jax.random.randint(r4, (B, 2), -m, m + 1)
        images = jax.vmap(lambda im, s: jnp.roll(im, (s[0], s[1]), axis=(0, 1)))(images, sh)
        c = H // 4
        cy = jax.random.randint(r5, (B,), 0, H - c + 1)
        cx = jax.random.randint(r6, (B,), 0, W - c + 1)
        yy = jnp.arange(H)[None, :, None]; xx = jnp.arange(W)[None, None, :]
        box = (yy >= cy[:, None, None]) & (yy < cy[:, None, None] + c) & (xx >= cx[:, None, None]) & (xx < cx[:, None, None] + c)
        bg = jnp.array([40.0 / 127.5 - 1.0] * 3 + [-1.0] * (images.shape[-1] - 3))  # RGBA: cutout is transparent
        images = jnp.where(box[..., None], bg, images)

    return images


# ---------------------------------------------------------------------------
# Training step functions (pure JAX, JIT-compiled)
# ---------------------------------------------------------------------------

@partial(jax.jit, static_argnums=(0, 1, 9, 13))
def train_step_d(
    generator: PixelArtGenerator,
    discriminator: PixelArtDiscriminator,
    g_state: train_state.TrainState,
    d_state: train_state.TrainState,
    real_images: jnp.ndarray,          # [B, H, W, C]
    z: jnp.ndarray,                    # [B, z_dim] latent codes
    condition: Optional[jnp.ndarray],  # Conditioning (type depends on mode)
    ada_p: float,                      # ADA augmentation probability
    r1_gamma: float,                   # R1 penalty weight
    apply_r1: bool,                    # Whether to apply R1 this step (static)
    rng: jax.random.KeyArray,
    palette: jnp.ndarray,              # [B, N, 3] per-sample palette (ignored in rgb mode)
    temperature: float,                # Softmax temperature for PaletteLookup
    output_mode: str,                  # "rgb" | "palette_indexed"  (static)
    inst_sigma: float = 0.0,           # instance noise std on D inputs (traced)
) -> tuple[train_state.TrainState, dict]:
    """
    Discriminator training step.

    Returns updated d_state and loss metrics.
    """
    rng, noise_rng, aug_rng_real, aug_rng_fake = jax.random.split(rng, 4)
    lookup_cond = condition   # shade_rank colours from the row's palette even where dropout hides it
    if condition is not None and generator.cond_type == "vector":   # fold_in keeps the other rng streams unchanged
        condition = condvec.dropout(condition, generator.cond_layout, jax.random.fold_in(rng, 911))

    # Generate fake output (logits in palette mode, RGB in rgb mode)
    fake_output = generator.apply(
        {"params": g_state.params, "ema": g_state.ema_vars},
        z,
        condition,
        palette,
        train=True,
        rng=noise_rng,
        mutable=False,
    )
    if output_mode == "shade_rank":
        fake_images = shade_rank_rgb(fake_output, lookup_cond, generator.cond_layout, temperature)[1]
    elif output_mode == "palette_indexed":
        # Convert palette logits → RGB so D always receives 3-channel images
        if os.environ.get("PPGAN_GUMBEL") == "1":
            fake_output = fake_output + jax.random.gumbel(jax.random.fold_in(noise_rng, 7), fake_output.shape)
        if os.environ.get("PPGAN_SOFT") == "1":
            _pr = jax.nn.softmax(fake_output / temperature, axis=-1)
            fake_images = jnp.einsum("bhwn,bnc->bhwc", _pr, palette) if palette.ndim == 3 else jnp.einsum("bhwn,nc->bhwc", _pr, palette)
        else:
            if os.environ.get("PPGAN_SOFT") == "1":
                _pr = jax.nn.softmax(fake_output / temperature, axis=-1)
                fake_images = jnp.einsum("bhwn,bnc->bhwc", _pr, palette) if palette.ndim == 3 else jnp.einsum("bhwn,nc->bhwc", _pr, palette)
            else:
                fake_images = palette_lookup(fake_output, palette, temperature)
    else:
        fake_images = _snap_st(fake_output)
    fake_images = jax.lax.stop_gradient(fake_images)

    # Apply ADA augmentation
    real_aug = ada_augment(real_images, ada_p, aug_rng_real)
    fake_aug = ada_augment(fake_images, ada_p, aug_rng_fake)
    real_aug = real_aug + inst_sigma * jax.random.normal(jax.random.fold_in(aug_rng_real, 3), real_aug.shape)
    fake_aug = fake_aug + inst_sigma * jax.random.normal(jax.random.fold_in(aug_rng_fake, 3), fake_aug.shape)

    def d_loss_fn(d_params):
        real_logits = discriminator.apply({"params": d_params}, real_aug, _dc(generator, condition))
        fake_logits = discriminator.apply({"params": d_params}, fake_aug, _dc(generator, condition))

        losses = compute_d_loss(real_logits, fake_logits)
        total = losses["total"]

        # R1 gradient penalty (applied lazily every r1_interval steps)
        r1_loss = jnp.zeros(())
        if apply_r1:
            def d_logit_sum(images):
                return jnp.sum(
                    discriminator.apply({"params": d_params}, images, _dc(generator, condition))
                )
            r1_grads = jax.grad(d_logit_sum)(real_aug)
            r1_penalty = jnp.mean(jnp.sum(r1_grads ** 2, axis=(1, 2, 3)))
            r1_loss = (r1_gamma / 2.0) * r1_penalty
            total = total + r1_loss

        return total, {**losses, "r1": r1_loss}

    (loss, metrics), grads = jax.value_and_grad(d_loss_fn, has_aux=True)(
        d_state.params
    )

    d_state = d_state.apply_gradients(grads=grads)

    return d_state, metrics


@partial(jax.jit, static_argnums=(0, 1, 11), static_argnames=("lambda_ms",))
def train_step_g(
    generator: PixelArtGenerator,
    discriminator: PixelArtDiscriminator,
    g_state: GANTrainState,
    d_state: train_state.TrainState,
    z: jnp.ndarray,                   # [B, z_dim]
    condition: Optional[jnp.ndarray],
    ada_p: float,
    ema_beta: float,                   # EMA decay for generator
    rng: jax.random.KeyArray,
    palette: jnp.ndarray,             # [B, N, 3] per-sample palette (ignored in rgb mode)
    temperature: float,               # Softmax temperature for PaletteLookup
    output_mode: str,                 # "rgb" | "palette_indexed"  (static)
    lambda_entropy: float = 0.0,      # Slot entropy regularisation weight (decays over time)
    lambda_ms: float = 0.0,           # mode-seeking weight (static)
    inst_sigma: float = 0.0,          # instance noise std on D inputs (traced)
) -> tuple[GANTrainState, dict]:
    """
    Generator training step.

    Returns updated g_state (with EMA) and loss metrics.
    """
    rng, noise_rng, aug_rng = jax.random.split(rng, 3)
    d_condition = lookup_cond = condition
    if condition is not None and generator.cond_type == "vector" and output_mode == "shade_rank":
        # swap before dropout: the lookup keeps each row's (swapped-in) palette, dropout only hides it from G and D
        lookup_cond, d_full = palette_swap(condition, generator.cond_layout,
                                           _pal_swap_frac(output_mode), jax.random.fold_in(rng, 912))
        r = jax.random.fold_in(rng, 911)
        condition = condvec.dropout(lookup_cond, generator.cond_layout, r)
        d_condition = condvec.dropout(d_full, generator.cond_layout, r)
    elif condition is not None and generator.cond_type == "vector":
        condition = condvec.dropout(condition, generator.cond_layout, jax.random.fold_in(rng, 911))
        condition, d_condition = palette_swap(condition, generator.cond_layout,
                                              _pal_swap_frac(), jax.random.fold_in(rng, 912))

    g_ema_vars = g_state.ema_vars

    # MSGAN pairs must share a label, else the term just rewards the label difference.
    if lambda_ms > 0 and condition is not None and os.environ.get("PPGAN_MS_SAMECOND") == "1":
        _h = z.shape[0] // 2
        condition = condition.at[_h:2 * _h].set(condition[:_h])
        d_condition = d_condition.at[_h:2 * _h].set(d_condition[:_h])
        lookup_cond = lookup_cond.at[_h:2 * _h].set(lookup_cond[:_h])

    def g_loss_fn(g_params):
        # mutable "ema" so the mapping net's w_avg (truncation centre) is actually tracked
        fake_output, new_vars = generator.apply(
            {"params": g_params, "ema": g_ema_vars},
            z,
            condition,
            palette,
            train=True,
            rng=noise_rng,
            mutable=["ema"],
        )
        if output_mode == "shade_rank":
            fake_output, fake_images = shade_rank_rgb(fake_output, lookup_cond, generator.cond_layout, temperature)
        elif output_mode == "palette_indexed":
            # palette_lookup is fully differentiable — gradients flow into G
            if os.environ.get("PPGAN_GUMBEL") == "1":
                fake_output = fake_output + jax.random.gumbel(jax.random.fold_in(noise_rng, 7), fake_output.shape)
            fake_images = palette_lookup(fake_output, palette, temperature)
        else:
            fake_images = _snap_st(fake_output)

        # Augment fake images before discriminating
        fake_aug = ada_augment(fake_images, ada_p, aug_rng)
        fake_aug = fake_aug + inst_sigma * jax.random.normal(jax.random.fold_in(aug_rng, 3), fake_aug.shape)

        fake_logits = discriminator.apply(
            {"params": d_state.params}, fake_aug, _dc(generator, d_condition)
        )

        losses = compute_g_loss(
            fake_logits, fake_images,
            palette_logits=(fake_output if output_mode in LOGIT_MODES else None),
            lambda_entropy=lambda_entropy,
        )
        # Distance from each fake pixel to its nearest palette colour (RGB mode), weight PPGAN_SNAP_PEN.
        _pen = float(os.environ.get("PPGAN_SNAP_PEN", "0"))
        if _pen > 0 and output_mode == "rgb" and os.environ.get("PPGAN_PEN_PALETTE"):
            import json as _json
            _pal = jnp.asarray(_json.load(open(os.environ["PPGAN_PEN_PALETTE"])), jnp.float32) / 127.5 - 1.0
            _d = jnp.min(jnp.sum((fake_images[..., :3][..., None, :] - _pal) ** 2, -1), -1)
            losses["snap_pen"] = _pen * jnp.mean(_d)
            losses["total"] = losses["total"] + losses["snap_pen"]
        # Palette adherence (vector runs): squared distance of each sprite pixel to the nearest colour of the
        # requested palette, rows whose palette slot survived dropout only, weight PPGAN_PAL_ADH. Real sprites score 0.
        _adh = float(os.environ.get("PPGAN_PAL_ADH", "0"))
        if _adh > 0 and condition is not None and generator.cond_type == "vector" and output_mode != "shade_rank":
            losses["pal_adh"] = _adh * palette_adherence(fake_images[..., :3], condition, generator.cond_layout)
            losses["total"] = losses["total"] + losses["pal_adh"]
        # Flatness: total variation between neighbouring sprite pixels (mask = not near the bg colour), weight PPGAN_TV.
        _tv = float(os.environ.get("PPGAN_TV", "0"))
        if _tv > 0:
            _rgb = fake_images[..., :3]
            _m = jax.lax.stop_gradient((jnp.sqrt(jnp.sum((_rgb - (40.0 / 127.5 - 1.0)) ** 2, -1)) > 30.0 / 127.5).astype(jnp.float32))
            _mx = _m[:, :, 1:] * _m[:, :, :-1]
            _my = _m[:, 1:] * _m[:, :-1]
            _dx = jnp.sum(jnp.abs(_rgb[:, :, 1:] - _rgb[:, :, :-1]), -1) * _mx
            _dy = jnp.sum(jnp.abs(_rgb[:, 1:] - _rgb[:, :-1]), -1) * _my
            losses["tv"] = _tv * (jnp.sum(_dx) + jnp.sum(_dy)) / (jnp.sum(_mx) + jnp.sum(_my) + 1.0)
            losses["total"] = losses["total"] + losses["tv"]
        # Mode-seeking (MSGAN): penalise z-distance / image-distance between batch halves.
        if lambda_ms > 0:
            h = z.shape[0] // 2
            d_img = jnp.mean(jnp.abs(fake_images[:h] - fake_images[h:2 * h]), axis=(1, 2, 3))
            d_z = jnp.mean(jnp.abs(z[:h] - z[h:2 * h]), axis=1)
            ms = lambda_ms * jnp.mean(d_z / (d_img + 1e-5))
            losses["ms"] = ms
            losses["total"] = losses["total"] + ms
        return losses["total"], ({**losses, "fake_images": fake_images}, new_vars.get("ema", g_ema_vars))

    (loss, (metrics, new_ema_vars)), grads = jax.value_and_grad(g_loss_fn, has_aux=True)(
        g_state.params
    )

    g_state = g_state.apply_gradients(grads=grads)
    g_state = g_state.replace(ema_vars=new_ema_vars)

    # Update EMA parameters
    new_ema = jax.tree_util.tree_map(
        lambda ema, p: ema * ema_beta + p * (1 - ema_beta),
        g_state.ema_params,
        g_state.params,
    )
    g_state = g_state.replace(ema_params=new_ema)

    return g_state, metrics


# ---------------------------------------------------------------------------
# Sample generation (uses EMA generator)
# ---------------------------------------------------------------------------

@partial(jax.jit, static_argnums=(0,))
def generate_samples(
    generator: PixelArtGenerator,
    g_state: GANTrainState,
    z: jnp.ndarray,
    condition: Optional[jnp.ndarray] = None,
    rng: Optional[jax.random.KeyArray] = None,
    palette: Optional[jnp.ndarray] = None,
) -> jnp.ndarray:
    """Generate images using EMA generator parameters."""
    return generator.apply(
        {"params": g_state.ema_params, "ema": g_state.ema_vars},
        z,
        condition,
        palette,
        train=False,
        rng=rng,
        truncation_psi=0.7,
        mutable=False,
    )


# ---------------------------------------------------------------------------
# Main Trainer class
# ---------------------------------------------------------------------------

class PixelGANTrainer:
    """
    High-level trainer for PixelGAN.

    Manages:
      - Model initialization
      - Training loop (G and D steps)
      - EMA tracking
      - ADA augmentation probability
      - Checkpointing
      - Sample generation and logging

    Usage:
        cfg = get_config(32)
        trainer = PixelGANTrainer(cfg)
        trainer.fit(dataset, epochs=100)
    """

    def __init__(
        self,
        config: PixelGANConfig,
        output_dir: Optional[str] = None,
        clear: bool = True,
    ):
        self.config = config
        self.arch = config.arch
        self.tcfg = config.training
        self.output_dir = Path(output_dir or config.training.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        if clear:
            self._clear_output_dir()

        # Build models
        self.generator = make_generator(config)
        self.discriminator = make_discriminator(config)

        # Initialize JAX random state
        self.rng = jax.random.PRNGKey(config.training.seed)

        # Training counters
        self.cur_kimg = 0
        self.cur_tick = 0
        self.ada_p = float(os.environ.get("PPGAN_ADA_FIXED_P", 0.0))  # ADA augmentation probability; fixed p applies from step 1

        # Option A: palette-indexed output state
        self._output_mode: str = self.arch.output_mode      # "rgb" | "palette_indexed"
        self._n_palette_colors: int = self.arch.n_palette_colors
        self._palette_temperature: float = 1.0
        self._last_palette: Optional[np.ndarray] = None     # [B, N, 3] from last batch
        self._total_steps: Optional[int] = None             # set in fit() for temp annealing
        self._fused_trace: list = []                        # per-step metrics in fast mode
        self._shade_fallback: Optional[np.ndarray] = None   # shade_rank: palette for rows with none (condvec.typical_palette)
        if self._output_mode == "shade_rank":
            if self.arch.cond_type != "vector" or "palette" not in [s for s, *_ in self.arch.cond_layout[0]]:
                raise ValueError("shade_rank needs a condition vector with the palette slot (PPGAN_CVEC=palette,...)")
            if self.arch.image_channels != 3:
                raise ValueError("shade_rank renders RGB on the 40-grey background: use --channels 3")

        # Initialize training states
        self._init_states()

        print(f"PixelGAN initialized:")
        print(f"  Image size:     {self.arch.image_size}×{self.arch.image_size}")
        print(f"  Output mode:    {self._output_mode}"
              + (f" ({self._n_palette_colors} colours)"
                 if self._output_mode == "palette_indexed" else "")
              + (f" (palette-blind G: {self.generator.shade_palblind})" if self._output_mode == "shade_rank" else ""))
        print(f"  Dataset type:   {self.tcfg.dataset_type}")
        print(f"  Output:         {self.output_dir}")
        print(f"  G params: {self._count_params(self.g_state.params):,}")
        print(f"  D params: {self._count_params(self.d_state.params):,}")

    def _clear_output_dir(self):
        """Remove previous samples and checkpoints from output_dir."""
        import shutil
        # Delete old sample PNGs
        for f in self.output_dir.glob("samples_*.png"):
            f.unlink()
        # Delete checkpoints subtree
        ckpt_dir = self.output_dir / "checkpoints"
        if ckpt_dir.exists():
            shutil.rmtree(ckpt_dir)

    def _count_params(self, params: dict) -> int:
        """Count total parameters in a pytree."""
        return sum(x.size for x in jax.tree_util.tree_leaves(params))

    def _init_states(self):
        """Initialize generator and discriminator training states."""
        self.rng, g_rng, d_rng, z_rng = jax.random.split(self.rng, 4)

        # Dummy inputs for initialization
        B = self.tcfg.batch_size
        H = W = self.arch.image_size
        C = self.arch.image_channels

        dummy_z = jnp.zeros((B, self.arch.z_dim))
        dummy_img = jnp.zeros((B, H, W, C))

        # Initialize generator (pass rng so noise_scale params are created)
        _cond = self.arch.cond_type in ("class", "vector")
        if self.arch.cond_type == "vector":
            dummy_c = jnp.zeros((B, self.arch.cond_layout[2]), jnp.float32)
        else:
            dummy_c = (jnp.zeros((B, 2) if os.environ.get("PPGAN_COND2") else (B,), jnp.int32)) if _cond else None
        g_vars = self.generator.init(
            {"params": g_rng},
            dummy_z,
            dummy_c,
            train=True,
            rng=jax.random.PRNGKey(0),
        )

        # Initialize discriminator
        d_vars = self.discriminator.init(
            {"params": d_rng},
            dummy_img,
            _dc(self.generator, dummy_c) if _cond else None,
        )

        # Build optimizers
        g_optimizer = optax.chain(
            optax.clip_by_global_norm(1.0),
            optax.adam(self.tcfg.g_lr, self.tcfg.g_beta1, self.tcfg.g_beta2),
        )
        d_optimizer = optax.chain(
            optax.clip_by_global_norm(1.0),
            optax.adam(self.tcfg.d_lr, self.tcfg.d_beta1, self.tcfg.d_beta2),
        )

        g_params = g_vars["params"]

        g_ema_vars = g_vars.get("ema", {})

        self.g_state = GANTrainState.create(
            apply_fn=self.generator.apply,
            params=g_params,
            tx=g_optimizer,
            ema_params=g_params,  # Start EMA = params
            ema_vars=g_ema_vars,
        )

        self.d_state = train_state.TrainState.create(
            apply_fn=self.discriminator.apply,
            params=d_vars["params"],
            tx=d_optimizer,
        )

    def _compute_ema_beta(self) -> float:
        """EMA decay factor, with rampup at start of training."""
        B = self.tcfg.batch_size
        ema_nimg = self.tcfg.ema_kimg * 1000
        if self.tcfg.ema_rampup is not None:
            rampup_nimg = self.cur_kimg * 1000 * self.tcfg.ema_rampup
            ema_nimg = min(ema_nimg, rampup_nimg)
        ema_beta = 0.5 ** (B / max(ema_nimg, 1e-8))
        return float(ema_beta)

    def _update_ada(self, real_sign: float, batch_size: int):
        """
        Update ADA augmentation probability based on discriminator sign.

        Target: ada_target fraction of real images scored as real.
        If D is too good (sign > target), increase augmentation.
        If D is struggling (sign < target), decrease augmentation.
        """
        if os.environ.get("PPGAN_ADA_FIXED_P"):
            self.ada_p = float(os.environ["PPGAN_ADA_FIXED_P"])
            return
        target = float(os.environ.get("PPGAN_ADA_TARGET", self.tcfg.ada_target))
        ada_kimg = self.tcfg.ada_kimg
        ada_interval = self.tcfg.ada_interval

        adjustment = (
            np.sign(real_sign - target)
            * (batch_size * ada_interval)
            / (ada_kimg * 1000)
        )
        self.ada_p = float(np.clip(self.ada_p + adjustment, 0.0, 1.0))

    def _save_samples(self, step: int, n_samples: int = 16):
        """Generate and save sample images as an upscaled RGB grid."""
        try:
            from PIL import Image
            import numpy as np_

            self.rng, z_rng = jax.random.split(self.rng)
            z = jax.random.normal(z_rng, (n_samples, self.arch.z_dim))

            self.rng, gen_rng = jax.random.split(self.rng)

            # Build per-sample palette array for generator conditioning
            sample_palettes_jnp = None
            sample_palettes_np  = None
            if self._output_mode == "palette_indexed" and self._last_palette is not None:
                B_pal = self._last_palette.shape[0]
                reps  = (n_samples + B_pal - 1) // B_pal
                sample_palettes_np  = np_.tile(self._last_palette, (reps, 1, 1))[:n_samples]
                sample_palettes_jnp = jnp.array(sample_palettes_np)

            _sc = None
            if self.arch.cond_type in ("class", "vector") and getattr(self, "_last_cond", None) is not None:
                _lc = np.asarray(self._last_cond)
                _sc = jnp.asarray(np.resize(_lc, (n_samples,) + _lc.shape[1:]))
            images = generate_samples(self.generator, self.g_state, z, _sc, gen_rng,
                                       palette=sample_palettes_jnp)

            if self._output_mode == "shade_rank":
                _c = _sc if _sc is not None else jnp.zeros((n_samples, self.arch.cond_layout[2]))
                _, rgb = shade_rank_rgb(images, _c, self.arch.cond_layout, 1.0, self._shade_fallback)
                images_np = np_.round((np_.asarray(rgb) + 1.0) * 127.5).clip(0, 255).astype(np_.uint8)
            # Option A: palette-indexed → convert logits to uint8 RGB per sample
            elif self._output_mode == "palette_indexed" and sample_palettes_np is not None:
                indices = np_.array(decode_to_indices(images))  # [n_samples, H, W]
                images_np_list = []
                for i in range(n_samples):
                    pal_f  = sample_palettes_np[i]                                      # [N,3] float32
                    pal_u8 = np_.round((np_.clip(pal_f, -1, 1) + 1) * 127.5).astype(np_.uint8)
                    images_np_list.append(indices_to_rgb_numpy(indices[i], pal_u8))     # [H,W,3]
                images_np = np_.stack(images_np_list)                                   # [n,H,W,3]
            else:
                # RGB mode: standard denormalize [-1,1] -> [0,255]
                images_np = np_.array(images)
                images_np = ((images_np + 1.0) * 127.5).clip(0, 255).astype(np_.uint8)

            n_cols = min(8, n_samples)
            n_rows = (n_samples + n_cols - 1) // n_cols
            H = W = self.arch.image_size
            # In palette_indexed mode images_np is always 3-channel RGB regardless
            # of arch.image_channels, so derive C from the actual array.
            C = images_np.shape[-1]
            scale = max(1, 128 // H)  # Upscale tiny sprites for visibility

            grid_h = n_rows * H * scale
            grid_w = n_cols * W * scale

            if C == 4:
                # Composite RGBA output onto a checkerboard so the alpha is visible
                cs = max(scale, 8)
                checker = np_.indices((grid_h, grid_w)).sum(axis=0) // cs % 2
                bg = np_.where(checker[:, :, None] == 0, 204, 153).astype(np_.uint8)
                bg = np_.repeat(bg, 3, axis=2)  # grey tones -> RGB
                grid = bg.copy()
                for i, img in enumerate(images_np):
                    r, c = divmod(i, n_cols)
                    img_big = np_.repeat(np_.repeat(img, scale, axis=0), scale, axis=1)
                    y, x = r * H * scale, c * W * scale
                    rgb = img_big[:, :, :3].astype(np_.float32)
                    a   = img_big[:, :, 3:4].astype(np_.float32) / 255.0
                    bg_tile = bg[y:y+H*scale, x:x+W*scale].astype(np_.float32)
                    blended = (rgb * a + bg_tile * (1.0 - a)).clip(0, 255).astype(np_.uint8)
                    grid[y:y+H*scale, x:x+W*scale] = blended
                mode = "RGB"
            else:
                # RGB output: lay directly onto a dark background grid
                grid = np_.full((grid_h, grid_w, 3), 28, dtype=np_.uint8)
                for i, img in enumerate(images_np):
                    r, c = divmod(i, n_cols)
                    img_big = np_.repeat(np_.repeat(img, scale, axis=0), scale, axis=1)
                    y, x = r * H * scale, c * W * scale
                    grid[y:y+H*scale, x:x+W*scale] = img_big
                mode = "RGB"

            out_path = self.output_dir / f"samples_{step:06d}.png"
            Image.fromarray(grid, mode=mode).save(out_path)
            print(f"  Saved samples -> {out_path}")
        except Exception as e:
            import traceback
            print(f"  Warning: Could not save samples: {e}")
            traceback.print_exc()

    def _save_checkpoint(self, step: int):
        """Save model checkpoint."""
        try:
            import orbax.checkpoint as ocp

            ckpt = {
                "g_params": self.g_state.params,
                "g_ema_params": self.g_state.ema_params,
                "g_ema_vars": self.g_state.ema_vars,
                "d_params": self.d_state.params,
                "step": step,
                "cur_kimg": self.cur_kimg,
                "ada_p": self.ada_p,
                "cond_layout": condvec.layout_json(self.arch.cond_layout),   # rebuilds a "vector" G at inference
                # inference.py needs the palette to turn argmax indices back into colours
                "palette": None if self._last_palette is None else self._last_palette[0],
                "output_mode": self._output_mode,
                "shade_fallback": self._shade_fallback,
                "shade_palblind": bool(self.generator.shade_palblind),
            }
            ckpt_dir = self.output_dir / "checkpoints" / f"step_{step:06d}"
            ckpt_dir.mkdir(parents=True, exist_ok=True)

            # Simple numpy save as fallback
            import pickle
            with open(ckpt_dir / "checkpoint.pkl", "wb") as f:
                pickle.dump(jax.tree_util.tree_map(np.array, ckpt), f)

            print(f"  Saved checkpoint -> {ckpt_dir}")
        except Exception as e:
            print(f"  Warning: Could not save checkpoint: {e}")

    def load_checkpoint(self, path: str):
        """Load a checkpoint from disk."""
        import pickle
        ckpt_path = Path(path) / "checkpoint.pkl"
        with open(ckpt_path, "rb") as f:
            ckpt = pickle.load(f)

        self.g_state = self.g_state.replace(
            params=jax.tree_util.tree_map(jnp.array, ckpt["g_params"]),
            ema_params=jax.tree_util.tree_map(jnp.array, ckpt["g_ema_params"]),
        )
        self.d_state = self.d_state.replace(
            params=jax.tree_util.tree_map(jnp.array, ckpt["d_params"]),
        )
        self.cur_kimg = float(ckpt.get("cur_kimg", 0))
        self.ada_p = float(ckpt.get("ada_p", 0.0))
        print(f"Loaded checkpoint from {path} (kimg={self.cur_kimg:.1f})")

    def train_on_batch(
        self,
        batch: dict,
        step: int,
    ) -> dict:
        """
        Run one full training step (D update + G update).

        Args:
            batch: Dict from dataset loader
            step: Current training step

        Returns:
            metrics dict
        """
        B = self.tcfg.batch_size
        tcfg = self.tcfg

        # Extract real images and conditioning from batch
        if tcfg.dataset_type == "seed":
            real_images = jnp.array(batch["image"])
            condition = jnp.array(batch["label"]) if (self.arch.cond_type in ("class", "vector") and "label" in batch) else None
            if condition is not None:
                self._last_cond = np.asarray(batch["label"])
        elif tcfg.dataset_type == "text":
            real_images = jnp.array(batch["image"])
            condition = jnp.array(batch["tokens"])
        elif tcfg.dataset_type == "image_pair":
            real_images = jnp.array(batch["target"])
            condition = jnp.array(batch["source"])
        else:
            raise ValueError(f"Unknown dataset_type: {tcfg.dataset_type!r}")

        # Sample random latent codes
        self.rng, z_rng, d_rng, g_rng = jax.random.split(self.rng, 4)
        z = jax.random.normal(z_rng, (B, self.arch.z_dim))

        apply_r1 = (step % tcfg.r1_interval == 0)

        # ── Option A: palette & temperature ──────────────────────────────
        tau = get_palette_temperature(step, self._total_steps or 100_000)
        inst_sigma = float(os.environ.get("PPGAN_INST_NOISE", "0")) * max(0.0, 1.0 - step / max(1, self._total_steps or 100_000))
        if os.environ.get("PPGAN_TAU"):
            tau = float(os.environ["PPGAN_TAU"])
        self._palette_temperature = tau
        if "palette" in batch:
            palette = jnp.array(batch["palette"])       # [B, N, 3] float32 [-1,1]
            self._last_palette = np.array(batch["palette"])
        else:
            palette = jnp.zeros((B, self._n_palette_colors, 3))

        # ── Discriminator update ──────────────────────────────────────────
        # Scale r1_gamma by the interval: lazy reg applies (gamma*interval/2)*penalty
        # once every N steps so the *expected* penalty per step equals (gamma/2)*penalty.
        # Without this scaling, R1 is 16× weaker than intended and D's logits explode.
        r1_gamma_scaled = tcfg.r1_gamma * tcfg.r1_interval
        self.d_state, d_metrics = train_step_d(
            self.generator, self.discriminator,
            self.g_state, self.d_state,
            real_images, z, condition,
            self.ada_p, r1_gamma_scaled, apply_r1,
            d_rng,
            palette, tau, self._output_mode,
            inst_sigma,
        )

        # ── Generator update ──────────────────────────────────────────────
        self.rng, z_rng2 = jax.random.split(self.rng)
        z2 = jax.random.normal(z_rng2, (B, self.arch.z_dim))
        ema_beta = self._compute_ema_beta()

        # Decay entropy regularisation weight to 0 over the first half of the run (max 15k steps).
        # Early on it encourages crisp slot assignments; after that the GAN
        # gradient is strong enough and keeping it on drives pixels into the
        # transparent slot (blank outputs).
        _entropy_warmup = min(15_000, max(1, (self._total_steps or 100_000) // 2))
        lambda_entropy = (
            0.05 * max(0.0, 1.0 - step / _entropy_warmup)
            if self._output_mode in LOGIT_MODES
            else 0.0
        )
        if self._output_mode in LOGIT_MODES and os.environ.get("PPGAN_ENT_FLOOR"):
            lambda_entropy = max(lambda_entropy, float(os.environ["PPGAN_ENT_FLOOR"]))

        self.g_state, g_metrics = train_step_g(
            self.generator, self.discriminator,
            self.g_state, self.d_state,
            z2, condition,
            self.ada_p, ema_beta,
            g_rng,
            palette, tau, self._output_mode,
            lambda_entropy=lambda_entropy,
            lambda_ms=float(os.environ.get("PPGAN_MS", "0")),
            inst_sigma=inst_sigma,
        )


        # Update ADA every ada_interval steps
        if step % tcfg.ada_interval == 0:
            real_sign = float(d_metrics.get("real_sign", 0.0))
            self._update_ada(real_sign, B)

        return {
            "g_loss": float(g_metrics["total"]),
            "d_loss": float(d_metrics["total"]),
            "d_real": float(d_metrics["real"]),
            "d_fake": float(d_metrics["fake"]),
            "r1": float(d_metrics.get("r1", 0.0)),
            "ada_p": self.ada_p,
            "ema_beta": ema_beta,
            "lambda_entropy": lambda_entropy,
        }

    # ------------------------------------------------------------------
    # Fast path: one jitted D+G step, data resident on device, no host sync between logs
    # ------------------------------------------------------------------

    def _host_schedule(self, step: int) -> dict:
        """Per-step scalars exactly as train_on_batch computes them (host floats)."""
        tau = get_palette_temperature(step, self._total_steps or 100_000)
        inst_sigma = float(os.environ.get("PPGAN_INST_NOISE", "0")) * max(0.0, 1.0 - step / max(1, self._total_steps or 100_000))
        if os.environ.get("PPGAN_TAU"):
            tau = float(os.environ["PPGAN_TAU"])
        _entropy_warmup = min(15_000, max(1, (self._total_steps or 100_000) // 2))
        lambda_entropy = (0.05 * max(0.0, 1.0 - step / _entropy_warmup)
                          if self._output_mode in LOGIT_MODES else 0.0)
        if self._output_mode in LOGIT_MODES and os.environ.get("PPGAN_ENT_FLOOR"):
            lambda_entropy = max(lambda_entropy, float(os.environ["PPGAN_ENT_FLOOR"]))
        return {"tau": tau, "inst": inst_sigma, "ema_beta": self._compute_ema_beta(), "lam_ent": lambda_entropy}

    def _build_step_fn(self, data: dict):
        """One jitted D-then-G step, same updates as train_on_batch. R1 and the ADA update are
        static (4 compiled variants), not lax.cond: XLA:CPU runs convs inside control flow ~80x slower."""
        tcfg = self.tcfg
        B, zdim = tcfg.batch_size, self.arch.z_dim
        gen, disc, mode = self.generator, self.discriminator, self._output_mode
        r1_gamma_scaled = tcfg.r1_gamma * tcfg.r1_interval
        lambda_ms = float(os.environ.get("PPGAN_MS", "0"))
        ada_delta = (B * tcfg.ada_interval) / (tcfg.ada_kimg * 1000)
        ada_target = float(os.environ.get("PPGAN_ADA_TARGET", tcfg.ada_target))
        if os.environ.get("PPGAN_ADA_FIXED_P"):
            ada_delta = 0.0
            self.ada_p = float(os.environ["PPGAN_ADA_FIXED_P"])
        n_pal = self._n_palette_colors

        def step_fn(apply_r1, do_ada, g_state, d_state, rng, ada_p, idx, tau, inst, ema_beta, lam_ent):
            rng, z_rng, d_rng, g_rng = jax.random.split(rng, 4)
            z = jax.random.normal(z_rng, (B, zdim))
            real = data["image"][idx]
            cond = data["label"][idx] if "label" in data else None
            pal = data["palette"][idx] if "palette" in data else jnp.zeros((B, n_pal, 3))
            d_state, dm = train_step_d(gen, disc, g_state, d_state, real, z, cond, ada_p, r1_gamma_scaled,
                                       apply_r1, d_rng, pal, tau, mode, inst)
            rng, z_rng2 = jax.random.split(rng)
            z2 = jax.random.normal(z_rng2, (B, zdim))
            g_state, gm = train_step_g(gen, disc, g_state, d_state, z2, cond, ada_p, ema_beta, g_rng,
                                       pal, tau, mode, lambda_entropy=lam_ent, lambda_ms=lambda_ms, inst_sigma=inst)
            if do_ada:
                ada_p = jnp.clip(ada_p + jnp.sign(dm["real_sign"] - ada_target) * ada_delta, 0.0, 1.0)
            out = {"g_loss": gm["total"], "d_loss": dm["total"], "d_real": dm["real"],
                   "d_fake": dm["fake"], "r1": dm["r1"], "ada_p": ada_p}
            if "pal_adh" in gm:
                out["pal_adh"] = gm["pal_adh"]
            return g_state, d_state, rng, ada_p, out

        # _fast_outer_jit=False runs the same two compiled steps as stock (used to prove equivalence)
        return jax.jit(step_fn, static_argnums=(0, 1)) if getattr(self, "_fast_outer_jit", True) else step_fn

    def _row_order(self, dataset):
        """Row ids per step in exactly the order infinite_loader(dataset, B) would yield them."""
        B, n, epoch = self.tcfg.batch_size, len(dataset), 0
        while True:
            dataset.shuffle(42 + epoch)
            for batch_idx in range(math.ceil(n / B)):
                start = batch_idx * B
                yield np.array([dataset._indices[(start + i) % n] for i in range(B)], np.int32)
            epoch += 1

    def _fit_fast(self, dataset, steps, log_every, sample_every, checkpoint_every):
        """Same updates as fit(); per-step metrics stay on device until a log step. Plain-text log."""
        B, tcfg = self.tcfg.batch_size, self.tcfg
        rows = sorted(set(int(r) for r in dataset._indices))
        decoded = {r: dataset.decode_row(r) for r in rows}
        n_rows = max(rows) + 1
        first = decoded[rows[0]]
        img = np.zeros((n_rows,) + first["image"].shape, np.float32)
        for r, d in decoded.items():
            img[r] = d["image"]
        data = {"image": jnp.asarray(img)}
        pal = None
        if "palette" in first:
            pal = np.zeros((n_rows,) + first["palette"].shape, np.float32)
            for r, d in decoded.items():
                pal[r] = d["palette"]
            data["palette"] = jnp.asarray(pal)
        labels = getattr(dataset, "_labels", None)
        use_cond = self.arch.cond_type in ("class", "vector") and labels is not None
        if use_cond:
            data["label"] = jnp.asarray(labels)
        step_fn = self._build_step_fn(data)
        order = self._row_order(dataset)
        ada_p = jnp.float32(self.ada_p)
        pending = []
        t_start = time.time()
        print(f"\nTraining PixelGAN for {steps:,} steps (fast path, {len(rows)} sprites on device)", flush=True)
        for step in range(1, steps + 1):
            idx = next(order)
            sc = self._host_schedule(step)
            self.g_state, self.d_state, self.rng, ada_p, m = step_fn(
                step % tcfg.r1_interval == 0, step % tcfg.ada_interval == 0,
                self.g_state, self.d_state, self.rng, ada_p, idx,
                sc["tau"], sc["inst"], sc["ema_beta"], sc["lam_ent"])
            self.cur_kimg += B / 1000.0      # as fit() does after each train_on_batch
            pending.append(m)
            self._palette_temperature = sc["tau"]
            if step % log_every == 0 or step == steps:
                trace = jax.device_get(pending)
                pending = []
                self._fused_trace.extend(trace)
                last = trace[-1]
                self.ada_p = float(last["ada_p"])
                elapsed = time.time() - t_start
                print(f"Step {step:6d} | kimg {self.cur_kimg:6.1f} | G {last['g_loss']:.3f} | "
                      f"D {last['d_loss']:.3f} | R1 {max(t['r1'] for t in trace):.3f} | ADA {self.ada_p:.3f} | "
                      + (f"PAL {np.mean([t['pal_adh'] for t in trace]):.4f} | " if "pal_adh" in last else "") +
                      f"{step / elapsed:.2f} steps/s", flush=True)
            if step % sample_every == 0 or step % checkpoint_every == 0:
                self.ada_p = float(ada_p)
                if pal is not None:
                    self._last_palette = pal[idx]
                if use_cond:
                    self._last_cond = np.asarray(labels)[idx]
                if step % sample_every == 0:
                    self._save_samples(step)
                if step % checkpoint_every == 0:
                    self._save_checkpoint(step)
        self.ada_p = float(ada_p)
        if pal is not None:
            self._last_palette = pal[idx]
        if use_cond:
            self._last_cond = np.asarray(labels)[idx]
        print(f"\nTraining complete! {self.cur_kimg:.1f} kimg processed", flush=True)
        self._save_checkpoint(steps)
        self._save_samples(steps)

    # ------------------------------------------------------------------
    # Rich terminal UI helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _make_bar_progress(label: str, color: str, width: int = 36):
        """Create a single-task Progress bar used as a metric gauge."""
        from rich.progress import Progress, BarColumn, TextColumn
        return Progress(
            TextColumn(f"[{color}]{label}[/{color}]"),
            BarColumn(bar_width=width, complete_style=color, finished_style=color),
            TextColumn("{task.fields[val]}", style="bold"),
            expand=False,
        )

    # ------------------------------------------------------------------

    def fit(
        self,
        dataset,
        steps: Optional[int] = None,
        log_every: int = 100,
        sample_every: int = 500,
        checkpoint_every: int = 2000,
    ):
        """
        Full training loop.  Shows a rich multi-bar terminal UI when
        stdout is a TTY; falls back to plain text otherwise.

        Args:
            dataset: A ParquetDataset or iterable yielding batches
            steps: Number of training steps (None = use total_kimg)
            log_every: Print metrics every N steps
            sample_every: Save sample images every N steps
            checkpoint_every: Save checkpoint every N steps
        """
        import sys
        from ..training.dataset import infinite_loader

        if steps is None:
            steps = (self.tcfg.total_kimg * 1000) // self.tcfg.batch_size

        self._total_steps = steps  # used by train_on_batch for temperature annealing
        if self._output_mode == "shade_rank" and getattr(dataset, "_labels", None) is not None:
            self._shade_fallback = condvec.typical_palette(dataset._labels, self.arch.cond_layout)
        if os.environ.get("PPGAN_FAST") == "1" and self.tcfg.dataset_type == "seed" and hasattr(dataset, "decode_row"):
            return self._fit_fast(dataset, steps, log_every, sample_every, checkpoint_every)
        loader = infinite_loader(dataset, self.tcfg.batch_size)
        t_start = time.time()

        # ── Try to load rich + halo ──────────────────────────────────────
        try:
            import halo as _halo
            from rich.progress import (
                Progress, BarColumn, TextColumn,
                TimeRemainingColumn, TimeElapsedColumn,
                SpinnerColumn, MofNCompleteColumn, TaskProgressColumn,
            )
            from rich.console import Console, Group
            from rich.live import Live
            from rich.rule import Rule
            _rich = True
        except ImportError:
            _rich = False

        if not _rich:
            # ── Plain-text fallback ──────────────────────────────────────
            print(f"\n{'='*60}\nTraining PixelGAN for {steps:,} steps\n{'='*60}")
            for step in range(1, steps + 1):
                batch = next(loader)
                metrics = self.train_on_batch(batch, step)
                self.cur_kimg += self.tcfg.batch_size / 1000.0
                if step % log_every == 0:
                    elapsed = time.time() - t_start
                    kimg_s = self.cur_kimg / elapsed
                    g, d = metrics['g_loss'], metrics['d_loss']
                    collapse = " *** COLLAPSE? G+D both < 0.05 — consider restarting ***" \
                        if g < 0.05 and d < 0.05 else ""
                    print(
                        f"Step {step:6d} | kimg {self.cur_kimg:6.1f} | "
                        f"G {g:.3f} | D {d:.3f} | "
                        f"R1 {metrics['r1']:.3f} | ADA {metrics['ada_p']:.3f} | "
                        f"{kimg_s:.2f} kimg/s{collapse}"
                    )
                if step % sample_every == 0:
                    self._save_samples(step)
                if step % checkpoint_every == 0:
                    self._save_checkpoint(step)
                    print(f"  Saved checkpoint -> {self.output_dir}/checkpoints/step_{step:06d}")
            print(f"\nTraining complete! {self.cur_kimg:.1f} kimg processed")
            self._save_checkpoint(steps)
            self._save_samples(steps)
            return

        # ── Rich UI ──────────────────────────────────────────────────────
        console = Console(highlight=False)
        arch = self.arch
        console.print(Rule(
            f"[bold cyan]PixelGAN {arch.image_size}×{arch.image_size}  "
            f"· {self.tcfg.dataset_type}  ·  {steps:,} steps[/bold cyan]",
            style="cyan",
        ))

        # ── Step 1: JIT compilation spinner ─────────────────────────────
        sp = _halo.Halo(
            text=" Compiling JAX kernels… (takes a few minutes on first run)",
            spinner="dots12", color="cyan", stream=sys.stderr,
        )
        sp.start()
        t0 = time.time()
        batch = next(loader)
        metrics = self.train_on_batch(batch, 1)
        self.cur_kimg += self.tcfg.batch_size / 1000.0
        sp.succeed(f" Kernels compiled in {time.time() - t0:.1f}s")

        # ── Build multi-progress layout ─────────────────────────────────
        # Loss scale caps for bar fill (values above cap fill bar 100%)
        _G_CAP   = 3.0
        _D_CAP   = 3.0
        _R1_CAP  = 10.0
        _SPD_CAP = 0.3   # kimg/s

        # Main training bar (has ETA + elapsed)
        p_train = Progress(
            SpinnerColumn("dots2", style="cyan"),
            TextColumn("[bold cyan]Training  [/bold cyan]"),
            BarColumn(bar_width=40, complete_style="bold cyan",
                      finished_style="bold green"),
            TaskProgressColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            TextColumn("[dim]ETA[/dim]"),
            TimeRemainingColumn(),
            TextColumn("{task.fields[speed]}", style="yellow"),
            console=console,
            expand=False,
        )
        t_train = p_train.add_task(
            "Training", total=steps, speed="",
        )
        p_train.advance(t_train, 1)  # step 1 already done

        # Metric gauge bars
        p_g   = self._make_bar_progress("  G loss   ", "bold blue")
        p_d   = self._make_bar_progress("  D loss   ", "bold magenta")
        p_r1  = self._make_bar_progress("  R1       ", "bold yellow")
        p_ada = self._make_bar_progress("  ADA p    ", "bold green")
        p_spd = self._make_bar_progress("  Speed    ", "bold bright_yellow")

        t_g   = p_g.add_task("g",   total=1000, val="—", start=False)
        t_d   = p_d.add_task("d",   total=1000, val="—", start=False)
        t_r1  = p_r1.add_task("r1", total=1000, val="—", start=False)
        t_ada = p_ada.add_task("ada", total=1000, val="—", start=False)
        t_spd = p_spd.add_task("spd", total=1000, val="—", start=False)

        def _refresh(step: int, m: dict, speed: float):
            g, d, r1, ada = m["g_loss"], m["d_loss"], m["r1"], m["ada_p"]
            p_train.update(t_train, completed=step,
                           speed=f"{speed:.3f} kimg/s")
            p_g.update(t_g,   completed=int(min(g   / _G_CAP,   1.0) * 1000),
                       val=f"[{'green' if 0.2 < g < 2.5 else 'red'}]{g:.4f}[/]")
            p_d.update(t_d,   completed=int(min(d   / _D_CAP,   1.0) * 1000),
                       val=f"[{'green' if 0.2 < d < 2.5 else 'red'}]{d:.4f}[/]")
            p_r1.update(t_r1,  completed=int(min(r1  / _R1_CAP,  1.0) * 1000),
                        val=f"{r1:.4f}")
            p_ada.update(t_ada, completed=int(min(ada, 1.0) * 1000),
                         val=f"[cyan]{ada:.3f}[/cyan]")
            p_spd.update(t_spd, completed=int(min(speed / _SPD_CAP, 1.0) * 1000),
                         val=f"[yellow]{speed:.3f} kimg/s[/yellow]")

        live_group = Group(p_train, p_g, p_d, p_r1, p_ada, p_spd)

        with Live(live_group, console=console, refresh_per_second=8):
            for step in range(2, steps + 1):
                batch = next(loader)
                metrics = self.train_on_batch(batch, step)
                self.cur_kimg += self.tcfg.batch_size / 1000.0

                if step % log_every == 0:
                    elapsed = time.time() - t_start
                    speed = self.cur_kimg / elapsed if elapsed > 0 else 0.0
                    _refresh(step, metrics, speed)

                if step % sample_every == 0:
                    path = self.output_dir / f"samples_{step:06d}.png"
                    self._save_samples(step)
                    console.print(
                        f"  [bold green]✓[/bold green] Saved samples   "
                        f"[dim]→ {path}[/dim]  [dim](step {step:,})[/dim]"
                    )

                if step % checkpoint_every == 0:
                    ckpt = self.output_dir / "checkpoints" / f"step_{step:06d}"
                    self._save_checkpoint(step)
                    console.print(
                        f"  [bold cyan]✓[/bold cyan]  Checkpoint saved "
                        f"[dim]→ {ckpt}[/dim]  [dim](step {step:,})[/dim]"
                    )

        console.print(Rule(
            f"[bold green]Training complete — {self.cur_kimg:.1f} kimg[/bold green]",
            style="green",
        ))
        self._save_checkpoint(steps)
        self._save_samples(steps)
