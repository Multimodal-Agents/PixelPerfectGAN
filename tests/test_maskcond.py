"""Silhouette mask condition: resize per block, zero-init identity, dropout, adherence, training, inference, sweep."""
import io, json, os, subprocess, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from pixelgan.models.generator import make_generator, mask_area_resize
from pixelgan.models.discriminator import make_discriminator
from pixelgan.training import maskcond
from pixelgan.utils.config import get_config

ROOT = os.path.join(os.path.dirname(__file__), "..")


def _png(a, mode):
    b = io.BytesIO(); Image.fromarray(a, mode).save(b, "PNG"); return b.getvalue()


def _df(n=16, k=4):
    rng = np.random.default_rng(0)
    rows = []
    for i in range(n):
        im = np.zeros((32, 32, 4), np.uint8)
        h, w = 8 + 2 * (i % 8), 6 + (i % 5) * 3
        im[30 - h:30, 16 - w // 2:16 + w // 2] = (*rng.integers(80, 255, 3), 255)
        rows.append({"seed": i, "image": _png(im, "RGBA"), "palette": rng.uniform(-1, 1, 24).tolist(),
                     "palette_mask": [1.0] * 5 + [0.0] * 3, "cluster": i % k, "scalars": [0.3, 5.0, 0.8, 0.4],
                     "temp": 1.0, "humid": 0.5, "tags": "volcanic" if i % 2 else "", "biome": ["desert", "swamp"][i % 2]})
    return pd.DataFrame(rows)


def _cfg(mask, cond="none", layout=()):
    cfg = get_config(32, batch_size=8, dataset_type="seed", image_channels=3)
    cfg.arch.d_base_channels = 32
    cfg.arch.use_mask = mask
    if cond == "vector":
        cfg.arch.cond_type, cfg.arch.cond_layout = "vector", layout
    elif cond == "class":
        cfg.arch.cond_type, cfg.arch.num_classes = "class", 4
    return cfg


def _init(cfg):
    g = make_generator(cfg)
    z = jnp.zeros((8, cfg.arch.z_dim))
    return g, g.init({"params": jax.random.PRNGKey(0)}, z, None, train=True, rng=jax.random.PRNGKey(0))


def _mask_batch(n=8):
    m = np.zeros((n, 32, 32, 1), np.float32)
    for i in range(n):
        m[i, 4 + i:28, 8:24 - i] = 1
    return jnp.asarray(m)


def test_mask_resize_to_each_block_resolution():
    m = np.zeros((1, 32, 32, 2), np.float32)
    m[0, 8:24, 0:16, 0] = 1; m[..., 1] = 1
    g, gv = _init(_cfg(True))
    blocks = sorted(int(k[5:]) for k in gv["params"]["synthesis"] if k.startswith("mask_"))
    assert blocks == [8, 16, 32]                          # the 32x32 config's block outputs: 4->8->16->32
    for r in blocks:
        out = np.asarray(mask_area_resize(jnp.asarray(m), r))
        assert out.shape == (1, r, r, 2) and (out[..., 1] == 1).all()
        assert np.isclose(out[..., 0].mean(), 0.25) and out[..., 0].max() == 1
    assert np.allclose(mask_area_resize(jnp.asarray(m), 8)[0, 2:6, 0:4, 0], 1)
    odd = np.zeros((1, 32, 32, 1), np.float32); odd[0, 0, 0] = 1
    assert np.isclose(float(mask_area_resize(jnp.asarray(odd), 8)[0, 0, 0, 0]), 1 / 16)   # coverage, not nearest


def test_zero_init_mask_model_equals_no_mask_model():
    g1, v1 = _init(_cfg(True))
    g0, v0 = _init(_cfg(False))
    p1 = {k: v for k, v in v1["params"]["synthesis"].items() if not k.startswith("mask_")}
    assert jax.tree_util.tree_structure(p1) == jax.tree_util.tree_structure(v0["params"]["synthesis"])
    assert all(np.array_equal(a, b) for a, b in zip(jax.tree_util.tree_leaves(p1), jax.tree_util.tree_leaves(v0["params"]["synthesis"])))
    z = jax.random.normal(jax.random.PRNGKey(4), (8, 256))
    ref = g0.apply(v0, z, None, train=False)
    for m in (None, maskcond.with_presence(_mask_batch())):
        assert np.array_equal(np.asarray(g1.apply(v1, z, None, train=False, mask=m)), np.asarray(ref))
    # once gamma/beta move, the mask changes the sprite
    v2 = jax.tree_util.tree_map(lambda x: x, v1)
    v2["params"]["synthesis"]["mask_32"]["beta"]["kernel"] = jnp.ones_like(v1["params"]["synthesis"]["mask_32"]["beta"]["kernel"]) * 0.1
    a = g1.apply(v2, z, None, train=False, mask=maskcond.with_presence(_mask_batch()))
    b = g1.apply(v2, z, None, train=False)
    assert float(jnp.abs(a - b).mean()) > 1e-4


def test_param_trees_unchanged_with_flag_off(monkeypatch):
    monkeypatch.delenv("PPGAN_MASK", raising=False)
    cfg = get_config(32, batch_size=8, image_channels=3)
    assert cfg.arch.use_mask is False
    _, v = _init(cfg)
    assert not any("mask" in "/".join(map(str, p)) for p, _ in jax.tree_util.tree_flatten_with_path(v)[0])
    monkeypatch.setenv("PPGAN_MASK", "1")
    cfg_on = get_config(32, batch_size=8, image_channels=3)
    assert cfg_on.arch.use_mask is True
    x = jnp.zeros((8, 32, 32, 3))
    d0 = make_discriminator(cfg).init(jax.random.PRNGKey(1), x)
    d1 = make_discriminator(cfg_on).init(jax.random.PRNGKey(1), x)
    assert jax.tree_util.tree_structure(d0) == jax.tree_util.tree_structure(d1)    # D never sees the mask


def test_mask_dropout_zeroes_mask_and_presence():
    m = _mask_batch(64)
    all_drop = np.asarray(maskcond.dropout(m, jax.random.PRNGKey(0), 1.0))
    assert all_drop.shape == (64, 32, 32, 2) and (all_drop == 0).all()
    keep = np.asarray(maskcond.dropout(m, jax.random.PRNGKey(0), 0.0))
    assert (keep[..., 1] == 1).all() and np.array_equal(keep[..., 0], np.asarray(m)[..., 0])
    half = np.asarray(maskcond.dropout(m, jax.random.PRNGKey(0), 0.5))
    on = half[:, 0, 0, 1] == 1
    assert 10 < on.sum() < 54
    assert (half[~on] == 0).all() and np.array_equal(half[on, ..., 0], np.asarray(m)[on, ..., 0])


def test_mask_adherence():
    bg = 40 / 127.5 - 1
    m = _mask_batch(4)
    img = jnp.where(m > 0, jnp.array([0.8, -0.6, -0.6]), bg)
    mi = maskcond.with_presence(m)
    good = float(maskcond.adherence(img, mi))
    bad = float(maskcond.adherence(img, maskcond.with_presence(1 - m)))
    assert good < 0.1 and bad > 5.0
    assert float(maskcond.adherence(img, maskcond.with_presence(1 - m, jnp.zeros(4)))) == 0.0
    g = jax.grad(lambda x: maskcond.adherence(x, maskcond.with_presence(1 - m)))(img)
    assert np.isfinite(np.asarray(g)).all() and float(jnp.abs(g).sum()) > 0
    rgba = jnp.concatenate([img, jnp.where(m > 0, 1.0, -1.0)], -1)
    assert float(maskcond.adherence(rgba, mi)) < 1e-3 and float(maskcond.adherence(rgba, maskcond.with_presence(1 - m))) > 5


def test_mask_from_png(tmp_path):
    a = np.zeros((16, 16, 4), np.uint8); a[4:12, 2:6] = (200, 30, 30, 255)
    m = maskcond.mask_from_png(_png(a, "RGBA"), 32)
    assert m.shape == (32, 32) and m.sum() == 16 * 8 and m[8:24, 4:12].all()
    lum = np.zeros((32, 32), np.uint8); lum[0:10, 0:5] = 255
    assert maskcond.mask_from_png(_png(lum, "L"), 32).sum() == 50
    rgb = np.full((32, 32, 3), 40, np.uint8); rgb[3:5, 3:5] = (45, 40, 40); rgb[10:12, 10:13] = 220
    assert maskcond.mask_from_png(_png(rgb, "RGB"), 32, "bg").sum() == 6       # within 30 of the bg grey is bg


def _parquet(tmp_path):
    p = str(tmp_path / "set.parquet")
    _df().to_parquet(p)
    return p


@pytest.mark.parametrize("mode", ["vector", "class", "none"])
def test_fast_path_trains_with_mask(tmp_path, monkeypatch, capsys, mode):
    from pixelgan.training.dataset import load_dataset
    from pixelgan.training.trainer import PixelGANTrainer
    for k in ("PPGAN_CVEC", "PPGAN_LABEL_COL", "PPGAN_CVEC_K"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("PPGAN_FAST", "1"); monkeypatch.setenv("PPGAN_MASK", "1")
    if mode == "vector":
        monkeypatch.setenv("PPGAN_CVEC", "palette,cluster,scalars,biome")
    elif mode == "class":
        monkeypatch.setenv("PPGAN_LABEL_COL", "cluster")
    ds = load_dataset(path=_parquet(tmp_path), dataset_type="seed", image_size=32, image_channels=3, split="train")
    row = ds.decode_row(ds._indices[0])
    assert row["mask"].shape == (32, 32, 1) and 0 < row["mask"].sum() < 32 * 32
    assert ds.get_batch(4)["mask"].shape == (4, 32, 32, 1)
    cfg = _cfg(True, mode, ds.cond_layout)
    tr = PixelGANTrainer(cfg, output_dir=str(tmp_path / "run"))
    tr.fit(dataset=ds, steps=4, log_every=4, sample_every=4, checkpoint_every=100)
    last = tr._fused_trace[-1]
    assert np.isfinite(float(last["g_loss"])) and np.isfinite(float(last["d_loss"])) and np.isfinite(float(last["mask_adh"]))
    assert "MASK " in capsys.readouterr().out
    assert (tmp_path / "run" / "samples_000004.png").exists()


def test_mask_run_checkpoint_inference_and_sweep(tmp_path, monkeypatch):
    from pixelgan.training.dataset import load_dataset
    from pixelgan.training.trainer import PixelGANTrainer
    for k in ("PPGAN_LABEL_COL", "PPGAN_CVEC_K"):
        monkeypatch.delenv(k, raising=False)
    env_on = {"PPGAN_FAST": "1", "PPGAN_MASK": "1", "PPGAN_CVEC": "palette,cluster,scalars,biome"}
    for k, v in env_on.items():
        monkeypatch.setenv(k, v)
    path = _parquet(tmp_path)
    ds = load_dataset(path=path, dataset_type="seed", image_size=32, image_channels=3, split="train")
    run = tmp_path / "run"
    PixelGANTrainer(_cfg(True, "vector", ds.cond_layout), output_dir=str(run)).fit(
        dataset=ds, steps=4, log_every=4, sample_every=100, checkpoint_every=4)
    sprite = tmp_path / "shape.png"
    a = np.zeros((32, 32, 4), np.uint8); a[4:28, 12:20] = (90, 200, 60, 255)
    Image.fromarray(a, "RGBA").save(sprite)
    env = dict(os.environ, JAX_PLATFORMS="cpu", **env_on)
    inf = [sys.executable, os.path.join(ROOT, "scripts", "inference.py"), "--checkpoint", str(run / "checkpoints"),
           "--channels", "3", "--n-samples", "4", "--cond-palette", "#203010,#80c040"]
    for extra in (["--mask", str(sprite)], []):
        out = tmp_path / ("inf_m" if extra else "inf_n")
        r = subprocess.run(inf + ["--output", str(out)] + extra, env=env, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-2000:]
        assert "Silhouette mask" in r.stdout and (out / "generated_seeds.png").exists()
    palj = tmp_path / "pal.json"; json.dump([[40, 40, 40], [200, 60, 60], [10, 10, 10], [90, 200, 60]], open(palj, "w"))
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "variety_sweep.py"), str(run), path, str(palj), "--until", "4"],
                       env=dict(env, PPGAN_STEPS="4"), capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    rec = json.loads((run / "variety.jsonl").read_text().splitlines()[-1])
    for key in ("mask_iou", "mask_iou_shuf", "within", "pal_dist", "group_acc"):
        assert key in rec and rec[key] == rec[key], key
    assert 0 <= rec["mask_iou"] <= 1 and 0 <= rec["mask_iou_shuf"] <= 1


def test_inference_rejects_mask_on_a_no_mask_checkpoint(tmp_path, monkeypatch):
    from pixelgan.training.dataset import load_dataset
    from pixelgan.training.trainer import PixelGANTrainer
    for k in ("PPGAN_LABEL_COL", "PPGAN_CVEC", "PPGAN_MASK"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("PPGAN_FAST", "1")
    ds = load_dataset(path=_parquet(tmp_path), dataset_type="seed", image_size=32, image_channels=3, split="train")
    run = tmp_path / "run"
    PixelGANTrainer(_cfg(False), output_dir=str(run)).fit(dataset=ds, steps=2, log_every=2, sample_every=100, checkpoint_every=2)
    sprite = tmp_path / "s.png"; Image.fromarray(np.full((8, 8), 255, np.uint8), "L").save(sprite)
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "inference.py"), "--checkpoint", str(run / "checkpoints"),
                        "--channels", "3", "--n-samples", "2", "--mask", str(sprite), "--output", str(tmp_path / "o")],
                       env=dict(os.environ, JAX_PLATFORMS="cpu"), capture_output=True, text=True)
    assert r.returncode != 0 and "PPGAN_MASK" in r.stderr
