"""Regression tests for the defects that kept PixelPerfectGAN from pixel-perfect output."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import numpy as np

from pixelgan.models.generator import PixelArtGenerator
from pixelgan.models.mapping_network import MappingNetwork
from pixelgan.models.palette_head import palette_lookup


def _z(n=16, seed=1):
    return jax.random.normal(jax.random.PRNGKey(seed), (n, 256))


def test_mapping_output_has_unit_scale_and_depends_on_z():
    m = MappingNetwork(num_ws=3)
    z = _z()
    v = m.init(jax.random.PRNGKey(0), z)
    w = m.apply(v, z, mutable=["ema"])[0][:, 0]
    assert float(jnp.abs(w).mean()) > 1e-2
    assert float(w.std(0).mean()) > 1e-2


def test_generator_output_depends_on_z_without_noise():
    g = PixelArtGenerator(image_size=32, image_channels=3)
    z = _z()
    v = g.init({"params": jax.random.PRNGKey(0)}, z, None, train=True, rng=jax.random.PRNGKey(0))
    out = g.apply(v, z, None, train=False)
    assert float(out.std(0).mean()) > 1e-3


def test_palette_lookup_forward_is_exactly_on_palette():
    pal = jnp.array([[-0.686, -0.686, -0.686], [1.0, 0.0, 0.0], [0.0, 1.0, -1.0], [0.2, 0.3, 0.4]])
    logits = jax.random.normal(jax.random.PRNGKey(0), (2, 8, 8, 4))
    rgb = palette_lookup(logits, pal, 0.5)
    d = jnp.min(jnp.sum((rgb[..., None, :] - pal) ** 2, -1), -1)
    assert float(d.max()) < 1e-10


def test_palette_lookup_still_has_gradient():
    pal = jnp.array([[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]])
    logits = jax.random.normal(jax.random.PRNGKey(0), (1, 4, 4, 2))
    g = jax.grad(lambda l: palette_lookup(l, pal, 0.5).sum())(logits)
    assert float(jnp.abs(g).sum()) > 0


def test_slot0_palette_colour_matches_rendered_background():
    from pixelgan.data.indexed_format import IndexedSprite, decode_indexed_row
    idx = np.zeros((8, 8), np.uint8); idx[2:6, 2:6] = 1
    pal = np.array([[0, 0, 0], [200, 50, 50]], np.uint8)
    row = {"index_map": idx.tobytes(), "palette": pal.tobytes(), "n_colors": 1}
    image, palette = decode_indexed_row(row, target_size=8, n_palette_slots=5)
    bg_pixel = image[0, 0]
    assert np.allclose(palette[0], bg_pixel, atol=1e-6)


def test_ada_keeps_pixels_on_palette():
    from pixelgan.training.trainer import ada_augment
    pal = jnp.array([[-0.686, -0.686, -0.686], [1.0, 0.0, 0.0]])
    idx = jax.random.randint(jax.random.PRNGKey(0), (8, 16, 16), 0, 2)
    imgs = pal[idx]
    out = ada_augment(imgs, 1.0, jax.random.PRNGKey(3))
    d = jnp.min(jnp.sum((out[..., None, :] - pal) ** 2, -1), -1)
    assert float(d.max()) < 1e-10


def test_padded_palette_slots_are_background():
    from pixelgan.data.indexed_format import decode_indexed_row
    idx = np.zeros((8, 8), np.uint8); idx[2:6, 2:6] = 1
    pal = np.array([[0, 0, 0], [200, 50, 50]], np.uint8)
    row = {"index_map": idx.tobytes(), "palette": pal.tobytes(), "n_colors": 1}
    image, palette = decode_indexed_row(row, target_size=8, n_palette_slots=5)
    assert np.allclose(palette[2:], image[0, 0], atol=1e-6)


def test_rgba_to_indexed_keeps_transparency_and_black_outline_apart():
    from PIL import Image
    from pixelgan.data.indexed_format import rgba_to_indexed
    a = np.zeros((6, 6, 4), np.uint8)            # transparent, stored as (0,0,0,0)
    a[1:5, 1:5] = (0, 0, 0, 255)                 # black outline
    a[2:4, 2:4] = (200, 40, 40, 255)             # fill
    s = rgba_to_indexed(Image.fromarray(a, "RGBA"), max_colors=4)
    assert (s.index_map[a[..., 3] == 0] == 0).all()
    assert (s.index_map[a[..., 3] > 0] > 0).all()


def test_rgba_to_indexed_quantized_sprite_has_no_holes():
    from PIL import Image
    from pixelgan.data.indexed_format import rgba_to_indexed
    a = np.zeros((4, 4, 4), np.uint8); a[..., 3] = 255
    a[..., 0] = np.arange(16).reshape(4, 4) * 16; a[..., 1] = 50; a[0, 0, 3] = 0
    s = rgba_to_indexed(Image.fromarray(a, "RGBA"), max_colors=4)
    assert (s.index_map > 0).sum() == 15
