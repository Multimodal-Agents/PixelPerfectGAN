#!/usr/bin/env python3
"""
PixelGAN Inference Script.

Generate pixel art from a trained PixelGAN model.

Modes:
  - seed: Generate images from random seeds (unconditional)
  - text: Generate images from text prompts
  - interpolate: Interpolate between two latent codes
  - grid: Generate a grid of samples

Usage:
    # Generate 16 random sprites
    python scripts/inference.py --checkpoint runs/pixelgan/checkpoints \
        --size 32 --n-samples 16

    # Generate from specific seeds
    python scripts/inference.py --checkpoint runs/... --mode seed \
        --seeds 42,1337,9999

    # Text-conditioned generation
    python scripts/inference.py --checkpoint runs/... --mode text \
        --prompts "galaga bee alien" "zelda link character"

    # Latent interpolation (morphing between sprites)
    python scripts/inference.py --checkpoint runs/... --mode interpolate \
        --seed-a 42 --seed-b 1337 --n-steps 8

    # Quality/diversity tradeoff via truncation
    python scripts/inference.py --checkpoint runs/... --truncation 0.5

    # Condition-vector checkpoints (PPGAN_CVEC runs): a real row, or slots by hand; omitted slots are
    # dropped, and nothing given at all is an unconditional sample
    python scripts/inference.py --checkpoint runs/p3-cond --cond-from data.parquet --cond-row 7
    python scripts/inference.py --checkpoint runs/p3-cond --cond-palette "#2b1d0e,#7a4a1f,#5fae3c,#f0d040" \
        --temp 1 --humid 0

    # Silhouette-mask checkpoints (PPGAN_MASK=1 runs): pin the shape with a sprite PNG (alpha) or a binary PNG
    # (luminance >= 128 is the sprite); without --mask they sample with no mask
    python scripts/inference.py --checkpoint runs/mask --mask plant.png --cond-palette "#a0e0ff,#ffffff"
"""

import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def parse_args():
    parser = argparse.ArgumentParser(
        description="PixelGAN Inference",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--checkpoint", required=True,
                        help="Path to checkpoint directory or .pkl file")
    parser.add_argument("--size", type=int, default=32,
                        choices=[8, 16, 32, 64, 128, 256])
    parser.add_argument("--channels", type=int, default=4, choices=[3, 4])
    parser.add_argument("--mode", default="seed",
                        choices=["seed", "text", "interpolate", "grid"])
    parser.add_argument("--n-samples", type=int, default=16)
    parser.add_argument("--seeds", default=None,
                        help="Comma-separated seeds (e.g. '42,1337')")
    parser.add_argument("--prompts", nargs="*",
                        help="Text prompts for text mode")
    parser.add_argument("--seed-a", type=int, default=42)
    parser.add_argument("--seed-b", type=int, default=1337)
    parser.add_argument("--n-steps", type=int, default=8,
                        help="Interpolation steps")
    parser.add_argument("--truncation", type=float, default=0.7,
                        help="Truncation psi (1.0=diverse, 0.5=quality)")
    parser.add_argument("--output", default="outputs",
                        help="Output directory")
    parser.add_argument("--display-scale", type=int, default=8,
                        help="Nearest-neighbor upscale for saved images")
    parser.add_argument("--dataset-type", default="seed",
                        choices=["seed", "text", "image_pair"])
    c = parser.add_argument_group("condition vector (PPGAN_CVEC checkpoints)")
    c.add_argument("--cond-from", default=None, help="prepped parquet to take condition rows (and biome names) from")
    c.add_argument("--cond-row", default=None, help="comma-separated row numbers of --cond-from, cycled over samples")
    c.add_argument("--biome", default=None, help="take temp/humid/tags from the first --cond-from row of this biome")
    c.add_argument("--cond-palette", default=None, help="comma-separated #rrggbb, up to 8")
    c.add_argument("--cond-cluster", type=int, default=None)
    c.add_argument("--cond-scalars", default=None, help="fill,colours,symmetry,brightness as prep.py writes them")
    c.add_argument("--temp", type=float, default=None)
    c.add_argument("--humid", type=float, default=None)
    c.add_argument("--tags", default="", help="comma-separated biome tags")
    parser.add_argument("--mask", default=None,
                        help="silhouette PNG for mask checkpoints: alpha >= 128, or luminance >= 128 without alpha")
    return parser.parse_args()


def load_model(args):
    """Load generator from checkpoint."""
    import jax
    import jax.numpy as jnp
    import pickle
    import numpy as np
    from pixelgan.utils.config import get_config
    from pixelgan.models.generator import make_generator
    from pixelgan.training.trainer import GANTrainState
    import optax

    # Resolve checkpoint path — supports both:
    #   step_XXXXXX/checkpoint.pkl  (directory-based, trainer default)
    #   step_XXXXXX.pkl             (flat file, checkpoint.py utility)
    path = Path(args.checkpoint)
    if path.is_dir():
        # Look for step_XXXXXX/checkpoint.pkl (trainer format)
        ckpts = sorted(path.glob("step_*/checkpoint.pkl"))
        if not ckpts:
            # Fallback: flat step_*.pkl files
            ckpts = sorted(path.glob("checkpoints/step_*.pkl"))
        if not ckpts:
            ckpts = sorted(path.glob("step_*.pkl"))
        if not ckpts:
            raise FileNotFoundError(
                f"No checkpoints found in {path}\n"
                f"Expected: {path}/step_XXXXXX/checkpoint.pkl"
            )
        ckpt_path = ckpts[-1]
    elif path.is_file():
        ckpt_path = path
    else:
        # Maybe it's a step directory itself
        ckpt_path = path / "checkpoint.pkl"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    print(f"Loading checkpoint: {ckpt_path}")
    with open(ckpt_path, "rb") as f:
        ckpt = pickle.load(f)

    # Auto-detect image size from checkpoint weight shapes
    try:
        synthesis_params = ckpt["g_ema_params"]["synthesis"]
        blocks = [k for k in synthesis_params.keys() if k.startswith("block_")]
        detected_size = 4 * (2 ** len(blocks))
        if detected_size != args.size:
            print(f"  Note: checkpoint is --size {detected_size}, overriding --size {args.size}")
            args.size = detected_size
    except (KeyError, TypeError):
        pass  # Can't detect, use args.size as-is

    cfg = get_config(
        args.size,
        image_channels=args.channels,
        dataset_type=args.dataset_type,
    )
    # Palette-indexed checkpoints have a ToPaletteLogits head and must be decoded with argmax.
    palette = None
    try:
        head = ckpt["g_ema_params"]["synthesis"].get("to_palette_logits")
    except (KeyError, TypeError, AttributeError):
        head = None
    if head is not None:
        cfg.arch.output_mode = "palette_indexed"
        cfg.arch.n_palette_colors = int(np.asarray(head["kernel"]).shape[-1])
        if ckpt.get("palette") is None:
            raise ValueError("palette_indexed checkpoint has no saved palette; re-save it with the current trainer")
        palette = np.asarray(ckpt["palette"], np.float32)  # [N, 3] in [-1, 1]
        print(f"  Output mode: palette_indexed ({cfg.arch.n_palette_colors} colours)")
    from pixelgan.training import condvec
    layout = condvec.layout_from_json(ckpt.get("cond_layout"))
    if not layout and "cvec_fc1" in ckpt["g_ema_params"]:
        # checkpoint saved before the layout was stored: rebuild it as the dataset did (PPGAN_CVEC, PPGAN_CVEC_K)
        import os, pandas as pd
        if not args.cond_from:
            raise ValueError("condition-vector checkpoint without a stored layout: pass --cond-from and PPGAN_CVEC")
        slots = condvec.enabled_slots()
        k = int(os.environ.get("PPGAN_CVEC_K", 0)) or int(pd.read_parquet(args.cond_from, columns=["cluster"])["cluster"].max()) + 1
        layout = condvec.make_layout(slots, k, condvec.drop_probs(slots))
    if layout:
        cfg.arch.cond_type, cfg.arch.cond_layout = "vector", layout
        print(f"  Condition vector: {[s for s, *_ in layout[0]]}, dim {layout[2]}")
    syn = ckpt["g_ema_params"].get("synthesis", {}) if hasattr(ckpt["g_ema_params"], "get") else {}
    cfg.arch.use_mask = bool(ckpt.get("use_mask", False)) or any(k.startswith("mask_") for k in syn)
    if cfg.arch.use_mask:
        print(f"  Silhouette mask: {'from ' + args.mask if args.mask else 'none (no-mask path)'}")
    elif args.mask:
        raise ValueError("--mask given but this checkpoint was trained without PPGAN_MASK=1")
    generator = make_generator(cfg)

    # We only need EMA params for inference
    ema_params = jax.tree_util.tree_map(jnp.array, ckpt["g_ema_params"])
    ema_vars = jax.tree_util.tree_map(jnp.array, ckpt.get("g_ema_vars", {}))
    step = ckpt.get("step", 0)
    kimg = ckpt.get("cur_kimg", 0)
    print(f"  Detected size: {args.size}×{args.size} | Step: {step:,} | kimg: {kimg:.1f}")

    return generator, ema_params, ema_vars, cfg, palette


def save_image_grid(images_np, output_path, scale=4):
    """Save a grid of images."""
    from PIL import Image
    import numpy as np

    B, H, W, C = images_np.shape
    n_cols = min(8, B)
    n_rows = (B + n_cols - 1) // n_cols

    grid_h = n_rows * H * scale + n_rows * 2
    grid_w = n_cols * W * scale + n_cols * 2
    mode = "RGBA" if C == 4 else "RGB"
    grid = Image.new(mode, (grid_w, grid_h), (15, 15, 25, 255) if C == 4 else (15, 15, 25))

    for i, img_arr in enumerate(images_np):
        r, c = divmod(i, n_cols)
        img_big = np.repeat(np.repeat(img_arr, scale, axis=0), scale, axis=1)
        x = c * (W * scale + 2) + 1
        y = r * (H * scale + 2) + 1
        grid.paste(Image.fromarray(img_big, mode=mode), (x, y))

    grid.save(output_path)
    print(f"Saved -> {output_path}")


def main():
    args = parse_args()

    import jax
    import jax.numpy as jnp
    import numpy as np

    print(f"JAX: {jax.default_backend()} | Devices: {jax.devices()}")

    generator, ema_params, ema_vars, cfg, palette = load_model(args)

    def cond(n):
        """[n, dim] condition rows for a vector checkpoint, else None."""
        layout = cfg.arch.cond_layout
        if not layout:
            return None
        from pixelgan.training import condvec
        df = None
        if args.cond_from:
            import pandas as pd
            df = pd.read_parquet(args.cond_from)
        if args.cond_row:
            m = condvec.build_matrix(df, *condvec.layout_slots_k(layout))
            rows = [int(r) for r in args.cond_row.split(",")]
            return jnp.asarray(m[[rows[i % len(rows)] for i in range(n)]])
        temp, humid, tags = args.temp, args.humid, [t for t in args.tags.split(",") if t]
        if args.biome:
            r = df[df["biome"] == args.biome].iloc[0]
            temp = r["temp"] if temp is None else temp
            humid = r["humid"] if humid is None else humid
            tags = tags or [t for t in str(r["tags"]).split(",") if t]
        pal = None if not args.cond_palette else [
            [int(h.strip().lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)] for h in args.cond_palette.split(",")]
        sc = None if not args.cond_scalars else [float(x) for x in args.cond_scalars.split(",")]
        v = condvec.vector_from(layout, palette=pal, cluster=args.cond_cluster, scalars=sc,
                                temp=temp, humid=humid, tags=tags)
        return jnp.tile(jnp.asarray(v)[None], (n, 1))

    def mask(n):
        """[n, H, W, 2] [mask, present] from --mask, or None (the no-mask path)."""
        if not (cfg.arch.use_mask and args.mask):
            return None
        from pixelgan.training import maskcond
        m = maskcond.mask_from_png(Path(args.mask).read_bytes(), args.size)
        return maskcond.with_presence(jnp.tile(jnp.asarray(m)[None], (n, 1, 1)))

    def _pal(n):
        return None if palette is None else jnp.tile(jnp.asarray(palette)[None], (n, 1, 1))

    def to_uint8(images):
        if palette is None:
            return ((np.array(images) + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
        from pixelgan.models.palette_head import indices_to_rgb_numpy
        idx = np.array(jnp.argmax(images, axis=-1)).astype(np.uint8)
        pal_u8 = np.round((np.clip(palette, -1, 1) + 1) * 127.5).astype(np.uint8)
        return indices_to_rgb_numpy(idx, pal_u8, bg_rgb=tuple(int(c) for c in pal_u8[0]))

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    z_dim = cfg.arch.z_dim

    if args.mode == "seed":
        # Parse seeds or generate random ones
        if args.seeds:
            seed_list = [int(s) for s in args.seeds.split(",")]
        else:
            seed_list = list(range(args.n_samples))

        print(f"\nGenerating {len(seed_list)} images from seeds: {seed_list[:8]}...")

        z_list = []
        for seed in seed_list:
            z = jax.random.normal(jax.random.PRNGKey(seed), (z_dim,))
            z_list.append(np.array(z))

        z = jnp.array(np.stack(z_list))  # [N, z_dim]

        images = generator.apply(
            {"params": ema_params, "ema": ema_vars},
            z, cond(z.shape[0]),
            palette=_pal(z.shape[0]),
            truncation_psi=args.truncation,
            train=False,
            mutable=False,
            mask=mask(z.shape[0]),
        )

        images_np = to_uint8(images)
        save_image_grid(images_np, output / "generated_seeds.png", args.display_scale)

        # Also save individual images
        for i, (seed, img) in enumerate(zip(seed_list, images_np)):
            import io
            from PIL import Image
            img_big = np.repeat(np.repeat(img, args.display_scale, axis=0),
                                args.display_scale, axis=1)
            mode = "RGBA" if img.shape[2] == 4 else "RGB"
            Image.fromarray(img_big, mode=mode).save(output / f"seed_{seed:06d}.png")

    elif args.mode == "text":
        from pixelgan.training.dataset import tokenize_text

        prompts = args.prompts or [
            "galaga bee alien purple",
            "zelda link green character",
            "pacman ghost red blinky",
            "gold star item pixel art",
        ]

        print(f"\nGenerating {len(prompts)} images from text prompts...")

        tokens_list = [tokenize_text(p, cfg.arch.text_max_length) for p in prompts]
        tokens = jnp.array(np.stack(tokens_list))  # [N, seq_len]

        z = jax.random.normal(jax.random.PRNGKey(42), (len(prompts), z_dim))

        images = generator.apply(
            {"params": ema_params, "ema": ema_vars},
            z, tokens,
            palette=_pal(z.shape[0]),
            truncation_psi=args.truncation,
            train=False,
            mutable=False,
            mask=mask(z.shape[0]),
        )

        images_np = to_uint8(images)
        save_image_grid(images_np, output / "generated_text.png", args.display_scale)

        for prompt, img in zip(prompts, images_np):
            fname = prompt.replace(" ", "_")[:30] + ".png"
            img_big = np.repeat(np.repeat(img, args.display_scale, axis=0),
                                args.display_scale, axis=1)
            mode = "RGBA" if img.shape[2] == 4 else "RGB"
            from PIL import Image
            Image.fromarray(img_big, mode=mode).save(output / fname)

    elif args.mode == "interpolate":
        print(f"\nInterpolating from seed {args.seed_a} -> {args.seed_b} ({args.n_steps} steps)...")

        za = jax.random.normal(jax.random.PRNGKey(args.seed_a), (z_dim,))
        zb = jax.random.normal(jax.random.PRNGKey(args.seed_b), (z_dim,))

        # Spherical interpolation (slerp) for latent space
        def slerp(a, b, t):
            a_norm = a / (jnp.linalg.norm(a) + 1e-8)
            b_norm = b / (jnp.linalg.norm(b) + 1e-8)
            dot = jnp.clip(jnp.dot(a_norm, b_norm), -1.0, 1.0)
            omega = jnp.arccos(dot)
            # Handle near-parallel case
            sin_omega = jnp.sin(omega)
            safe = jnp.where(
                sin_omega < 1e-6,
                a * (1 - t) + b * t,
                jnp.sin((1 - t) * omega) / sin_omega * a +
                jnp.sin(t * omega) / sin_omega * b,
            )
            return safe

        ts = jnp.linspace(0, 1, args.n_steps)
        z_interp = jnp.stack([slerp(za, zb, t) for t in ts])  # [N, z_dim]

        images = generator.apply(
            {"params": ema_params, "ema": ema_vars},
            z_interp, cond(z_interp.shape[0]),
            palette=_pal(z_interp.shape[0]),
            truncation_psi=args.truncation,
            train=False,
            mutable=False,
            mask=mask(z_interp.shape[0]),
        )

        images_np = to_uint8(images)
        save_image_grid(images_np, output / "interpolation.png", args.display_scale)

        # Also save as animated GIF
        try:
            from PIL import Image
            frames = []
            for img in images_np:
                img_big = np.repeat(np.repeat(img, args.display_scale, axis=0),
                                    args.display_scale, axis=1)
                mode = "RGBA" if img.shape[2] == 4 else "RGB"
                frames.append(Image.fromarray(img_big, mode=mode).convert("RGBA"))

            gif_path = output / "interpolation.gif"
            frames[0].save(
                gif_path,
                save_all=True,
                append_images=frames[1:] + frames[::-1][1:],  # ping-pong
                duration=150,
                loop=0,
            )
            print(f"Saved GIF -> {gif_path}")
        except Exception as e:
            print(f"  (GIF creation failed: {e})")

    elif args.mode == "grid":
        n = args.n_samples
        print(f"\nGenerating {n}×{n} sample grid...")

        z = jax.random.normal(jax.random.PRNGKey(args.seed_a), (n, z_dim))
        images = generator.apply(
            {"params": ema_params, "ema": ema_vars},
            z, cond(z.shape[0]),
            palette=_pal(z.shape[0]),
            truncation_psi=args.truncation,
            train=False,
            mutable=False,
            mask=mask(z.shape[0]),
        )

        images_np = to_uint8(images)
        save_image_grid(images_np, output / "grid.png", args.display_scale)

    print(f"\nDone! Output saved to: {output}")


if __name__ == "__main__":
    main()
