"""shade_rank output mode: exact palette lookup, ST gradient, masking, exact recolour on a palette swap, fallback,
fast-path training, checkpoint -> inference.py -> variety_sweep.py."""
import json, os, subprocess, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from pixelgan.models.generator import make_generator
from pixelgan.models.palette_head import BG, shade_rank_palette, shade_rank_rgb
from pixelgan.training import condvec
from pixelgan.utils.config import get_config
from test_condvec import SLOTS, _df, _parquet

LAY = condvec.make_layout(SLOTS, 4, condvec.DEFAULT_DROP)
PAL_A = [[20, 20, 20], [200, 40, 40], [240, 200, 60], [90, 160, 255], [250, 250, 250]]
PAL_B = [[10, 30, 10], [40, 120, 40], [120, 200, 90], [60, 60, 200], [255, 230, 230]]


def _cond(pal, n=4, **kw):
    return jnp.asarray(np.stack([condvec.vector_from(LAY, palette=pal, cluster=1, temp=0.3, **kw)] * n))


def _table(pal):
    p = np.asarray(pal, np.float32)
    p = p[np.argsort(p @ np.array([0.299, 0.587, 0.114], np.float32))]
    return np.concatenate([[[BG] * 3], p / 127.5 - 1]).astype(np.float32)


def test_lookup_forward_is_exact_palette_colours():
    c = _cond(PAL_A)
    logits = jax.random.normal(jax.random.PRNGKey(0), (4, 8, 8, 9)) * 3
    ml, rgb = shade_rank_rgb(logits, c, LAY, 0.5)
    idx = np.asarray(jnp.argmax(ml, -1))
    np.testing.assert_array_equal(np.asarray(rgb), _table(PAL_A)[idx])
    assert (np.asarray(rgb)[idx == 0] == np.float32(BG)).all()      # bg = the grey reals are composited on


def test_gradient_flows_through_softmax():
    c = _cond(PAL_A)
    logits = jax.random.normal(jax.random.PRNGKey(1), (4, 8, 8, 9))
    g = jax.grad(lambda x: jnp.sum(shade_rank_rgb(x, c, LAY, 0.5)[1] ** 2))(logits)
    g = np.asarray(g)
    assert np.isfinite(g).all() and np.abs(g[..., :6]).sum() > 0
    assert (g[..., 6:] == 0).all()                                   # masked ranks get no gradient


def test_masked_slots_never_chosen():
    c = _cond(PAL_A[:3])                                             # 3 colours: ranks 4..8 masked
    logits = jnp.zeros((4, 8, 8, 9)).at[..., 4:].set(100.0)
    ml, rgb = shade_rank_rgb(logits, c, LAY)
    assert int(jnp.argmax(ml, -1).max()) <= 3
    used = {tuple(x) for x in np.asarray(rgb).reshape(-1, 3)}
    assert used <= {tuple(x) for x in _table(PAL_A[:3])}


def _gen(palblind=True):
    cfg = get_config(32, batch_size=4, dataset_type="seed", image_channels=3)
    cfg.arch.output_mode, cfg.arch.cond_type, cfg.arch.cond_layout = "shade_rank", "vector", LAY
    g = make_generator(cfg).clone(shade_palblind=palblind)
    z = jax.random.normal(jax.random.PRNGKey(7), (4, cfg.arch.z_dim))
    v = g.init({"params": jax.random.PRNGKey(0)}, z, _cond(PAL_A), train=True, rng=jax.random.PRNGKey(0))
    return g, v, z


def test_palette_swap_is_exact_recolour():
    g, v, z = _gen()
    ca, cb = _cond(PAL_A), _cond(PAL_B)                              # same colour count, other slots equal
    la, lb = (g.apply(v, z, c, train=False) for c in (ca, cb))
    ma, ra = shade_rank_rgb(la, ca, LAY)
    mb, rb = shade_rank_rgb(lb, cb, LAY)
    ia, ib = np.asarray(jnp.argmax(ma, -1)), np.asarray(jnp.argmax(mb, -1))
    np.testing.assert_array_equal(ia, ib)
    assert len(np.unique(ia)) > 1
    np.testing.assert_array_equal(np.asarray(rb), _table(PAL_B)[ib])
    np.testing.assert_array_equal(np.asarray(ra), _table(PAL_A)[ia])
    gs, vs, _ = _gen(palblind=False)                                 # not blind: G reads the colours
    assert float(jnp.abs(gs.apply(vs, z, ca, train=False) - gs.apply(vs, z, cb, train=False)).max()) > 0


def test_dropped_palette_uses_fallback():
    m = condvec.build_matrix(_df(8, 4), SLOTS, 4)
    fb = condvec.typical_palette(m, LAY)
    assert fb.shape == (32,) and any((fb == m[r, :32]).all() for r in range(8))
    g, v, z = _gen()
    c = _cond(None)                                                  # palette slot dropped
    _, keep = shade_rank_palette(c, LAY)
    assert not np.asarray(keep)[:, 1:].any()                         # no fallback: bg only
    ml, rgb = shade_rank_rgb(g.apply(v, z, c, train=False), c, LAY, 1.0, fb)
    rgb = np.asarray(rgb)
    table = np.concatenate([[[BG] * 3], fb[:24].reshape(8, 3)]).astype(np.float32)[np.r_[True, fb[24:] > 0]]
    assert np.isfinite(rgb).all() and {tuple(x) for x in rgb.reshape(-1, 3)} <= {tuple(x) for x in table}


def _train(tmp_path, monkeypatch, steps=4, ckpt_every=100):
    from pixelgan.training.dataset import load_dataset
    from pixelgan.training.trainer import PixelGANTrainer
    from test_condvec import _cfg
    for k in ("PPGAN_LABEL_COL", "PPGAN_CVEC_K", "PPGAN_PAL_ADH"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("PPGAN_FAST", "1")
    monkeypatch.setenv("PPGAN_CVEC", "palette,cluster,scalars,biome")
    df = _df(16, 4)
    df["biome"] = ["desert", "swamp"] * 8
    path = str(tmp_path / "set.parquet"); df.to_parquet(path)
    ds = load_dataset(path=path, dataset_type="seed", image_size=32, image_channels=3, split="train")
    cfg = _cfg("none")
    cfg.arch.output_mode, cfg.arch.cond_type, cfg.arch.cond_layout = "shade_rank", "vector", ds.cond_layout
    tr = PixelGANTrainer(cfg, output_dir=str(tmp_path / "run"))
    tr.fit(dataset=ds, steps=steps, log_every=steps, sample_every=steps, checkpoint_every=ckpt_every)
    return tr, path


def test_fast_path_trains_shade_rank(tmp_path, monkeypatch):
    monkeypatch.setenv("PPGAN_PAL_SWAP", "0.5")
    tr, _ = _train(tmp_path, monkeypatch)
    last = tr._fused_trace[-1]
    assert np.isfinite(float(last["g_loss"])) and np.isfinite(float(last["d_loss"]))
    assert (tmp_path / "run" / "samples_000004.png").exists()
    assert tr._shade_fallback is not None


def test_shade_rank_needs_palette_slot_and_rgb(tmp_path):
    from pixelgan.training.trainer import PixelGANTrainer
    from test_condvec import _cfg
    cfg = _cfg("none"); cfg.arch.output_mode = "shade_rank"
    with pytest.raises(ValueError, match="palette slot"):
        PixelGANTrainer(cfg, output_dir=str(tmp_path / "a"))
    cfg.arch.cond_type, cfg.arch.cond_layout, cfg.arch.image_channels = "vector", LAY, 4
    with pytest.raises(ValueError, match="channels 3"):
        PixelGANTrainer(cfg, output_dir=str(tmp_path / "b"))


def test_checkpoint_inference_and_sweep(tmp_path, monkeypatch):
    tr, path = _train(tmp_path, monkeypatch, steps=4, ckpt_every=4)
    run = tmp_path / "run"
    root = os.path.join(os.path.dirname(__file__), "..")
    env = dict(os.environ, JAX_PLATFORMS="cpu", PPGAN_CVEC="palette,cluster,scalars,biome")
    for extra in (["--cond-from", path, "--cond-row", "0,1"], ["--cond-palette", "#203010,#80c040", "--temp", "1"], []):
        r = subprocess.run([sys.executable, os.path.join(root, "scripts", "inference.py"), "--checkpoint", str(run / "checkpoints"),
                            "--channels", "3", "--n-samples", "4", "--output", str(tmp_path / "inf")] + extra,
                           env=env, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-2000:]
        assert "shade_rank" in r.stdout and (tmp_path / "inf" / "generated_seeds.png").exists()
    # --cond-palette: every pixel is the bg grey or one of the two requested colours
    from PIL import Image
    r = subprocess.run([sys.executable, os.path.join(root, "scripts", "inference.py"), "--checkpoint", str(run / "checkpoints"),
                        "--channels", "3", "--seeds", "1", "--display-scale", "1", "--output", str(tmp_path / "one"),
                        "--cond-palette", "#203010,#80c040"], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    px = {tuple(p) for p in np.asarray(Image.open(tmp_path / "one" / "seed_000001.png")).reshape(-1, 3)}
    assert px <= {(40, 40, 40), (0x20, 0x30, 0x10), (0x80, 0xc0, 0x40)}
    palj = tmp_path / "pal.json"; json.dump([[40, 40, 40], [200, 60, 60], [10, 10, 10], [90, 200, 60]], open(palj, "w"))
    r = subprocess.run([sys.executable, os.path.join(root, "scripts", "variety_sweep.py"), str(run), path, str(palj), "--until", "4"],
                       env=dict(env, PPGAN_STEPS="4"), capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    rec = json.loads((run / "variety.jsonl").read_text().splitlines()[-1])
    for key in ("within", "colours_per_sprite", "nn_gen", "pal_dist"):
        assert key in rec and rec[key] == rec[key], key
    assert rec["pal_dist"] < 1e-3                                    # exact by construction
