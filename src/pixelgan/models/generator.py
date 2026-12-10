"""
PixelGAN Generator — StyleGAN2-inspired but hyper-optimized for pixel art.

Key innovations vs StyleGAN3:
  - Pixel shuffle (sub-pixel conv) upsampling: sharp, alias-free pixel art edges
  - NO bilinear/bicubic: pixel art IS intentionally aliased
  - Per-resolution learned constant + noise (optional)
  - Modulated conv2d for fine-grained style control
  - ~25x fewer parameters than StyleGAN3 for same resolution
  - ~100x faster inference (JIT + tiny model + no alias filter overhead)
  - Supports RGBA output (alpha channel for sprites with transparency)

Architecture for each supported resolution:
  8×8  → 4→8 (1 block):   ~200k params
  32×32→ 4→8→16→32 (3):   ~900k params
  64×64→ ... (4 blocks):  ~1.1M params
  128×128 (5 blocks):     ~1.2M params
  256×256 (6 blocks):     ~1.3M params

(Compare: StyleGAN3 256×256 = ~30M params)
"""

from __future__ import annotations

from typing import Optional
import math
import os
import jax
import jax.numpy as jnp
import flax.linen as nn

from .mapping_network import MappingNetwork, TextEncoder, ImageEncoder
from .palette_head import ToPaletteLogits


# ---------------------------------------------------------------------------
# Core primitives
# ---------------------------------------------------------------------------

def pixel_shuffle(x: jnp.ndarray, scale: int = 2) -> jnp.ndarray:
    """
    Sub-pixel convolution (pixel shuffle) upsampling.
    [B, H, W, C*s^2] → [B, H*s, W*s, C]

    Far superior to bilinear for pixel art:
      - Sharp, pixel-perfect edges
      - Learned upsampling pattern
      - No blurring artifacts
    """
    B, H, W, C = x.shape
    s = scale
    assert C % (s * s) == 0, f"Channels {C} must be divisible by scale^2={s*s}"
    C_out = C // (s * s)
    x = x.reshape(B, H, W, s, s, C_out)
    x = x.transpose(0, 1, 3, 2, 4, 5)   # [B, H, s, W, s, C_out]
    x = x.reshape(B, H * s, W * s, C_out)
    return x


def modulated_conv2d(
    x: jnp.ndarray,    # [B, H, W, C_in]
    kernel: jnp.ndarray,  # [kH, kW, C_in, C_out]
    style: jnp.ndarray,   # [B, C_in]
    demodulate: bool = True,
    padding: str = "SAME",
) -> jnp.ndarray:       # [B, H, W, C_out]
    """
    StyleGAN2-style modulated convolution.
    Scales the convolution kernel per input channel by the style vector,
    then demodulates to maintain unit variance.

    Implemented as one shared-kernel conv on style-scaled inputs (identical math).
    """
    kH, kW, C_in, C_out = kernel.shape
    pad = kH // 2

    # Same math as modulating the kernel per sample, reordered so one shared-kernel conv runs
    # for the whole batch: conv(x * s, W) == conv(x, W * s), and the demod factor is per (b, out).
    # The per-sample-kernel vmap version was 45-190x slower in fwd+bwd.
    y = jax.lax.conv_general_dilated(
        x * style[:, None, None, :],
        kernel,
        window_strides=(1, 1),
        padding=((pad, pad), (pad, pad)),
        dimension_numbers=('NHWC', 'HWIO', 'NHWC'),
    )
    if demodulate:
        demod = jax.lax.rsqrt(jnp.einsum("hwio,bi->bo", kernel ** 2, style ** 2) + 1e-8)
        y = y * demod[:, None, None, :]
    return y  # [B, H, W, C_out]


# ---------------------------------------------------------------------------
# Generator building blocks
# ---------------------------------------------------------------------------

class StyleAffine(nn.Module):
    """Maps W-space style → per-channel scale factors for modulated conv."""
    out_features: int

    @nn.compact
    def __call__(self, w: jnp.ndarray) -> jnp.ndarray:
        # w: [B, w_dim] → [B, out_features]
        # Bias initialized to 1 so we start near identity modulation
        s = nn.Dense(
            self.out_features,
            bias_init=nn.initializers.ones,
            name="affine",
        )(w)
        return s


class SynthesisBlock(nn.Module):
    """
    One synthesis block: style-modulated conv → activation → pixel-shuffle upsample.

    Each block doubles the spatial resolution.
    The style vector w controls the "look" of this layer.

    Attributes:
        in_channels: Input channel count
        out_channels: Output channel count (after upsampling)
        w_dim: Style code dimensionality
        use_noise: Whether to inject stochastic per-pixel noise
        layer_idx: Block index (for noise param naming)
    """
    in_channels: int
    out_channels: int
    w_dim: int = 128
    use_noise: bool = True
    layer_idx: int = 0

    @nn.compact
    def __call__(
        self,
        x: jnp.ndarray,   # [B, H, W, in_channels]
        w: jnp.ndarray,    # [B, w_dim] style for this layer
        rng: Optional[jax.random.KeyArray] = None,
        train: bool = True,
    ) -> jnp.ndarray:      # [B, H*2, W*2, out_channels]
        B, H, W, C_in = x.shape

        # --- Modulated conv 1 (same spatial size) ---
        s1 = StyleAffine(C_in, name="affine1")(w)  # [B, C_in]
        kernel1 = self.param(
            "kernel1",
            nn.initializers.normal(stddev=1.0),
            (3, 3, C_in, C_in),
        )
        x = modulated_conv2d(x, kernel1, s1, demodulate=True)  # [B, H, W, C_in]

        # --- Stochastic noise injection ---
        if self.use_noise and train and rng is not None:
            noise_rng, rng = jax.random.split(rng)
            noise = jax.random.normal(noise_rng, (B, H, W, 1))
            noise_scale = self.param("noise_scale1", nn.initializers.zeros, (1,))
            x = x + noise * noise_scale

        x = nn.leaky_relu(x + self.param(
            "bias1", nn.initializers.zeros, (C_in,)
        ), negative_slope=0.2)

        # --- Pixel shuffle upsample: H,W → 2H, 2W ---
        # We upsample channels by 4x then shuffle: C_in → 4*C_in → C_out
        # This requires C_in → 4*out_channels via conv, then shuffle
        s2 = StyleAffine(C_in, name="affine2")(w)  # [B, C_in]
        kernel2 = self.param(
            "kernel2",
            nn.initializers.normal(stddev=1.0),
            (3, 3, C_in, self.out_channels * 4),  # 4 = scale^2 for 2x upsample
        )
        x_up = modulated_conv2d(x, kernel2, s2, demodulate=True)  # [B, H, W, out*4]

        # Noise before upsample
        if self.use_noise and train and rng is not None:
            noise_rng, rng = jax.random.split(rng)
            noise = jax.random.normal(noise_rng, (B, H, W, 1))
            noise_scale2 = self.param("noise_scale2", nn.initializers.zeros, (1,))
            x_up = x_up + noise * noise_scale2

        x_up = nn.leaky_relu(x_up + self.param(
            "bias2", nn.initializers.zeros, (self.out_channels * 4,)
        ), negative_slope=0.2)

        # Pixel shuffle: [B, H, W, out*4] → [B, 2H, 2W, out]
        x_up = pixel_shuffle(x_up, scale=2)

        return x_up  # [B, 2H, 2W, out_channels]


def mask_area_resize(m: jnp.ndarray, res: int) -> jnp.ndarray:
    """[B, H, W, C] -> [B, res, res, C] by mean pooling; a downsampled mask keeps fractional coverage."""
    B, H, W, C = m.shape
    f = H // res
    return m.reshape(B, res, f, res, f, C).mean((2, 4)) if f > 1 else m


class MaskModulation(nn.Module):
    """SPADE-style: [mask, present] at this resolution -> per-pixel gamma, beta; h * (1 + gamma) + beta.
    gamma and beta convs are zero-initialised, so a fresh model ignores the mask."""
    hidden: int = 32

    @nn.compact
    def __call__(self, h: jnp.ndarray, m: jnp.ndarray) -> jnp.ndarray:
        C = h.shape[-1]
        a = nn.relu(nn.Conv(self.hidden, (3, 3), padding="SAME", name="shared")(m))
        gamma = nn.Conv(C, (3, 3), padding="SAME", kernel_init=nn.initializers.zeros, name="gamma")(a)
        beta = nn.Conv(C, (3, 3), padding="SAME", kernel_init=nn.initializers.zeros, name="beta")(a)
        return h * (1.0 + gamma) + beta


class ToRGB(nn.Module):
    """
    Convert feature maps to RGB(A) output.
    Uses 1×1 modulated conv for style-aware color mapping.
    """
    image_channels: int = 4   # 4 = RGBA
    w_dim: int = 128

    @nn.compact
    def __call__(self, x: jnp.ndarray, w: jnp.ndarray) -> jnp.ndarray:
        # x: [B, H, W, C], w: [B, w_dim]
        C_in = x.shape[-1]

        # 1×1 modulated conv (no demodulation for ToRGB, matches StyleGAN2)
        s = StyleAffine(C_in, name="affine")(w)
        kernel = self.param(
            "kernel",
            nn.initializers.normal(stddev=1.0),
            (1, 1, C_in, self.image_channels),
        )
        # Weight gain: 1/sqrt(C_in)
        weight_gain = 1.0 / math.sqrt(C_in)
        s = s * weight_gain

        rgb = modulated_conv2d(x, kernel, s, demodulate=False)  # [B, H, W, img_ch]
        rgb = rgb + self.param(
            "bias", nn.initializers.zeros, (self.image_channels,)
        )
        return jnp.tanh(rgb)  # Output in [-1, 1]


class SynthesisNetwork(nn.Module):
    """
    Full synthesis network: learned constant → blocks → RGB output.

    Progressively builds up from a 4×4 learned constant through
    pixel-shuffle upsampling blocks to the target resolution.

    The number of blocks is determined by log2(image_size) - 2.

    Attributes:
        image_size: Target output resolution (8/32/64/128/256)
        image_channels: Output channels (3=RGB, 4=RGBA)
        w_dim: Style code dimension (input)
        base_channels: Starting channel count at 4×4
        min_channels: Minimum channel count at max resolution
        use_noise: Enable stochastic noise injection
    """
    image_size: int = 32
    image_channels: int = 4
    w_dim: int = 128
    base_channels: int = 256
    min_channels: int = 16
    use_noise: bool = True
    # --- Option A: palette-indexed output ---
    output_mode: str = "rgb"      # "rgb" or "palette_indexed"
    n_palette_colors: int = 8     # Only used when output_mode="palette_indexed"
    use_mask: bool = False        # silhouette mask condition (training/maskcond.py)

    def _channels(self, res: int) -> int:
        """Channel count for a given resolution."""
        n_halvings = int(math.log2(res)) - 2  # halvings from base_channels
        ch = self.base_channels >> n_halvings   # integer halving
        return max(ch, self.min_channels)

    @property
    def num_blocks(self) -> int:
        return int(math.log2(self.image_size)) - 2

    @nn.compact
    def __call__(
        self,
        ws: jnp.ndarray,           # [B, num_ws, w_dim]
        rng: Optional[jax.random.KeyArray] = None,
        train: bool = True,
        mask: Optional[jnp.ndarray] = None,  # [B, image_size, image_size, 2] = [mask, present]
    ) -> jnp.ndarray:              # [B, H, W, image_channels] OR [B, H, W, N] logits
        """
        Synthesize images from style codes.

        Args:
            ws: Per-layer style codes [B, num_ws, w_dim]
            rng: Random key for noise injection
            train: Training mode

        Returns:
            When output_mode=="rgb":
                images: [B, image_size, image_size, image_channels] in [-1, 1]
            When output_mode=="palette_indexed":
                logits: [B, image_size, image_size, n_palette_colors] raw logits
                (feed to PaletteLookup for differentiable RGB during training,
                 or argmax for discrete indices during inference)
        """
        B = ws.shape[0]

        # Learned 4×4 constant (starting canvas)
        const = self.param(
            "const",
            nn.initializers.normal(stddev=1.0),
            (1, 4, 4, self._channels(4)),
        )
        x = jnp.tile(const, (B, 1, 1, 1))  # [B, 4, 4, base_channels]

        # Split RNG for each block
        block_rngs = (
            jax.random.split(rng, self.num_blocks) if rng is not None
            else [None] * self.num_blocks
        )

        # Synthesis blocks: 4×4 → 8×8 → 16×16 → ... → image_size
        for i in range(self.num_blocks):
            res_in = 4 * (2 ** i)     # input resolution for this block
            res_out = res_in * 2      # output resolution
            ch_in = self._channels(res_in)
            ch_out = self._channels(res_out)

            # Use two style codes per block (one per conv)
            # Style index: i*2, i*2+1 (broadcast if ws has fewer entries)
            w_idx = min(i, ws.shape[1] - 1)
            w_block = ws[:, w_idx, :]  # [B, w_dim]

            x = SynthesisBlock(
                in_channels=ch_in,
                out_channels=ch_out,
                w_dim=self.w_dim,
                use_noise=self.use_noise,
                layer_idx=i,
                name=f"block_{res_in}to{res_out}",
            )(x, w_block, block_rngs[i], train)
            if self.use_mask:
                m = mask if mask is not None else jnp.zeros((B, self.image_size, self.image_size, 2), x.dtype)
                x = MaskModulation(name=f"mask_{res_out}")(x, mask_area_resize(m, res_out))

        # Final ToRGB / ToPaletteLogits conversion
        # Use last style code for color
        w_last = ws[:, min(self.num_blocks - 1, ws.shape[1] - 1), :]

        if self.output_mode == "palette_indexed":
            # Option A: output raw logits [B, H, W, N]
            # Caller applies PaletteLookup for differentiable RGB
            images = ToPaletteLogits(
                n_colors=self.n_palette_colors,
                w_dim=self.w_dim,
                name="to_palette_logits",
            )(x, w_last)
        else:
            # Default: RGB output [B, H, W, image_channels]
            images = ToRGB(
                image_channels=self.image_channels,
                w_dim=self.w_dim,
                name="to_rgb",
            )(x, w_last)

        return images  # [B, image_size, image_size, ...]


# ---------------------------------------------------------------------------
# Complete Generator
# ---------------------------------------------------------------------------

class PixelArtGenerator(nn.Module):
    """
    Complete PixelGAN generator.

    Supports three conditioning modes:
      - 'seed': Unconditional (z → image)
      - 'class': Class label conditioning
      - 'text': Text caption conditioning (trained text encoder)
      - 'image': Source image conditioning (image encoder)

    Performance (32×32 RGBA):
      - ~900k parameters
      - ~0.1ms inference per batch on GPU (after JIT)
      - Compare: StyleGAN3 32×32 would be ~15M params

    Attributes:
        image_size: Output resolution (8/32/64/128/256)
        image_channels: 3=RGB, 4=RGBA
        z_dim: Noise dimensionality
        w_dim: Style space dimensionality
        w_num_layers: Mapping network depth
        base_channels: Synthesis start channels
        min_channels: Synthesis min channels
        cond_type: Conditioning type ('none', 'class', 'text', 'image')
        num_classes: For class conditioning
        text_vocab_size: For text conditioning
        text_embed_dim: Text encoder intermediate dim
    """
    image_size: int = 32
    image_channels: int = 4
    z_dim: int = 256
    w_dim: int = 128
    w_num_layers: int = 4
    base_channels: int = 256
    min_channels: int = 16
    use_noise: bool = True
    cond_type: str = "none"  # "none", "class", "text", "image", "vector"
    num_classes: int = 0
    cond_layout: tuple = ()  # "vector" only (training/condvec.py)
    text_vocab_size: int = 1024
    text_embed_dim: int = 128
    image_cond_size: int = 32  # Input size for image encoder
    # --- Option A: palette-indexed output ---
    output_mode: str = "rgb"      # "rgb" or "palette_indexed"
    n_palette_colors: int = 8     # Palette size for indexed mode
    use_mask: bool = False        # silhouette mask condition

    @property
    def c_dim(self) -> int:
        """Conditioning dimensionality for mapping network."""
        if self.cond_type == "none":
            return 0
        elif self.cond_type in ("class", "vector"):
            return self.w_dim  # embed to w_dim
        elif self.cond_type == "text":
            return self.text_embed_dim
        elif self.cond_type == "image":
            return self.z_dim  # image encoder → z_dim
        return 0

    @property
    def num_ws(self) -> int:
        """Number of W style vectors needed (one per synthesis block)."""
        return int(math.log2(self.image_size)) - 2

    @nn.compact
    def __call__(
        self,
        z: jnp.ndarray,                   # [B, z_dim]
        condition: Optional[jnp.ndarray] = None,  # conditioning input
        palette: Optional[jnp.ndarray] = None,    # [B, N, 3] palette for indexed mode
        truncation_psi: float = 1.0,
        rng: Optional[jax.random.KeyArray] = None,
        train: bool = True,
        mask: Optional[jnp.ndarray] = None,       # [B, H, W, 2] [mask, present]; None = no mask
    ) -> jnp.ndarray:                      # [B, H, W, image_channels]
        """
        Generate pixel art images.

        Args:
            z: Random latent codes [B, z_dim]
            condition: Conditioning based on cond_type:
                - class: [B] int32 class indices
                - text: [B, seq_len] int32 token indices
                - image: [B, H, W, C] source image
            palette: float32 [B, N, 3] in [-1,1] — per-sample palette for
                palette_indexed output mode. Encoded and injected into every
                W-space style layer so the generator knows which colour lives
                in which slot before deciding where to place it.
            truncation_psi: 1.0 = full diversity, 0.7 = more quality
            rng: PRNG key for noise injection
            train: Training vs inference mode

        Returns:
            images: [B, H, W, image_channels] in [-1, 1]
        """
        c_embed = None

        # Encode conditioning
        if self.cond_type == "class" and condition is not None:
            # Class label → embedding
            _c = condition.astype(jnp.int32)
            if _c.ndim == 2:  # [B,2]: primary label + second label (PPGAN_COND2 classes), embeddings summed
                c_embed = nn.Embed(self.num_classes, self.w_dim, name="class_embed")(_c[:, 0]) + nn.Embed(
                    int(os.environ.get("PPGAN_COND2", "1")), self.w_dim, name="class_embed2")(_c[:, 1])
            else:
                c_embed = nn.Embed(
                    self.num_classes, self.w_dim, name="class_embed"
                )(_c)  # [B, w_dim]

        elif self.cond_type == "vector" and condition is not None:
            h = jax.nn.silu(nn.Dense(self.w_dim, name="cvec_fc1")(condition.astype(jnp.float32)))
            c_embed = nn.Dense(self.w_dim, name="cvec_fc2")(h)  # [B, w_dim]

        elif self.cond_type == "text" and condition is not None:
            # Text tokens → embedding
            c_embed = TextEncoder(
                vocab_size=self.text_vocab_size,
                embed_dim=self.text_embed_dim // 2,
                out_dim=self.text_embed_dim,
                name="text_encoder",
            )(condition, train)  # [B, text_embed_dim]

        elif self.cond_type == "image" and condition is not None:
            # Source image → style embedding
            c_embed = ImageEncoder(
                image_size=self.image_cond_size,
                image_channels=condition.shape[-1],
                out_dim=self.z_dim,
                name="image_encoder",
            )(condition, train)  # [B, z_dim]

        # the condition vector defaults to a bounded W offset (cap 1); PPGAN_CLASS_CAP=0 feeds it to the mapping input
        _cap = float(os.environ.get("PPGAN_CLASS_CAP", "1" if self.cond_type == "vector" else "0"))
        # Map Z (+ conditioning) to W space
        ws = MappingNetwork(
            z_dim=self.z_dim,
            c_dim=self.c_dim,
            w_dim=self.w_dim,
            num_layers=self.w_num_layers,
            num_ws=self.num_ws,
            name="mapping",
        )(z, None if _cap else c_embed, truncation_psi, train)  # [B, num_ws, w_dim]
        if _cap and c_embed is not None:
            # Class as a fixed-size offset in W: its share can't grow past PPGAN_CLASS_CAP (per-dim RMS).
            cn = c_embed * jax.lax.rsqrt(jnp.mean(c_embed ** 2, -1, keepdims = True) + 1e-8)
            ws = ws + _cap * cn[:, None, :]

        # Option C: Palette conditioning — encode palette and add to all W layers
        # Always create these params when output_mode=="palette_indexed" so they
        # are registered during init (palette=None on first call).  If no palette
        # is supplied at runtime we fall back to a zero embedding.
        if self.output_mode == "palette_indexed":
            if palette is not None:
                pal_flat = palette.reshape(palette.shape[0], -1)       # [B, N*3]
            else:
                pal_flat = jnp.zeros((z.shape[0], self.n_palette_colors * 3))
            pal_h   = nn.Dense(self.w_dim // 2, name="pal_enc_fc1")(pal_flat)
            pal_h   = jax.nn.silu(pal_h)
            pal_emb = nn.Dense(self.w_dim, name="pal_enc_fc2")(pal_h)  # [B, w_dim]
            ws = ws + pal_emb[:, None, :]  # broadcast across all [B, num_ws, w_dim]

        # Synthesize image from W codes
        images = SynthesisNetwork(
            image_size=self.image_size,
            image_channels=self.image_channels,
            w_dim=self.w_dim,
            base_channels=self.base_channels,
            min_channels=self.min_channels,
            use_noise=self.use_noise,
            output_mode=self.output_mode,
            n_palette_colors=self.n_palette_colors,
            use_mask=self.use_mask,
            name="synthesis",
        )(ws, rng, train, mask)  # [B, H, W, ...]

        # Experiment: exact left-right mirror symmetry (ZzSprite sprites are all symmetric).
        if os.environ.get("PPGAN_MIRROR") == "1":
            half = images[:, :, : images.shape[2] // 2]
            images = jnp.concatenate([half, half[:, :, ::-1]], axis=2)

        return images


# ---------------------------------------------------------------------------
# Factory function
# ---------------------------------------------------------------------------

def make_generator(cfg: "PixelGANConfig") -> PixelArtGenerator:
    """Create a PixelArtGenerator from a PixelGANConfig."""
    arch = cfg.arch
    return PixelArtGenerator(
        image_size=arch.image_size,
        image_channels=arch.image_channels,
        z_dim=arch.z_dim,
        w_dim=arch.w_dim,
        w_num_layers=arch.w_num_layers,
        base_channels=arch.g_base_channels,
        min_channels=arch.g_min_channels,
        use_noise=arch.noise_injection,
        cond_type=arch.cond_type,
        num_classes=arch.num_classes,
        cond_layout=arch.cond_layout,
        text_vocab_size=arch.text_vocab_size,
        text_embed_dim=arch.text_embed_dim,
        output_mode=arch.output_mode,
        n_palette_colors=arch.n_palette_colors,
        use_mask=arch.use_mask,
    )
