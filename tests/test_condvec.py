"""Condition vector (Phase 3): layout, dropout, G/D wiring, dataset + fast-path training, one-hot path intact."""
import io, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from pixelgan.training import condvec
from pixelgan.utils.config import get_config
from pixelgan.models.generator import make_generator
from pixelgan.models.discriminator import make_discriminator

SLOTS = ("palette", "cluster", "scalars", "biome")


def _df(n=8, k=4):
    rng = np.random.default_rng(0)
    rows = []
    for i in range(n):
        im = np.zeros((32, 32, 4), np.uint8)
        im[6:30, 10:22] = (*rng.integers(0, 255, 3), 255)
        b = io.BytesIO(); Image.fromarray(im, "RGBA").save(b, "PNG")
        rows.append({"seed": i, "image": b.getvalue(), "palette": rng.uniform(-1, 1, 24).tolist(),
                     "palette_mask": [1.0] * 5 + [0.0] * 3, "cluster": i % k,
                     "scalars": [0.3, 5.0, 0.8, 0.4], "temp": 1.0, "humid": 0.5,
                     "tags": "volcanic" if i % 2 else ""})
    return pd.DataFrame(rows)


def test_layout_and_matrix():
    df = _df()
    lay, flag0, dim = condvec.make_layout(SLOTS, 4, condvec.drop_probs(SLOTS, ""))
    assert [(s, b - a) for s, a, b, _ in lay] == [("palette", 32), ("cluster", 4), ("scalars", 4), ("biome", 8)]
    assert (flag0, dim) == (48, 52)
    m = condvec.build_matrix(df, SLOTS, 4)
    assert m.shape == (8, 52) and (m[:, 48:] == 1).all()
    assert np.allclose(m[:, :24], np.stack(df.palette))
    assert (m[np.arange(8), 32 + df.cluster] == 1).all() and m[:, 32:36].sum() == 8
    assert np.allclose(m[0, 36:40], [0.2, 0.25, 0.6, -0.2])
    assert np.allclose(m[:, 40:42], [1.0, 0.0])
    assert m[1, 42 + condvec.TAGS.index("volcanic")] == 1 and m[0, 42:48].sum() == 0


def test_layout_subset_and_missing_column():
    lay, flag0, dim = condvec.make_layout(("biome",), 0, {"biome": 0.2})
    assert dim == 9
    with pytest.raises(ValueError, match="prep.py"):
        condvec.build_matrix(_df().drop(columns=["cluster"]), ("cluster",), 4)
    with pytest.raises(ValueError, match="unknown"):
        condvec.enabled_slots("palette,colour")


def test_dropout_zeroes_whole_slots_with_their_flag():
    m = jnp.asarray(condvec.build_matrix(_df(), SLOTS, 4)) + 0.5   # no zeros, so a drop is visible
    lay = condvec.make_layout(SLOTS, 4, {"palette": 1.0, "cluster": 0.0, "scalars": 0.5, "biome": 0.0})
    out = np.asarray(condvec.dropout(m, lay, jax.random.PRNGKey(0)))
    assert (out[:, 0:32] == 0).all() and (out[:, 48] == 0).all()
    assert np.allclose(out[:, 32:36], m[:, 32:36]) and (out[:, 49] == 1.5).all()
    sc = out[:, 36:40]
    kept = out[:, 50] == 1.5
    assert np.allclose(sc[kept], np.asarray(m)[kept, 36:40]) and (sc[~kept] == 0).all()
    none = condvec.make_layout(SLOTS, 4, {s: 0.0 for s in SLOTS})
    assert condvec.dropout(m, none, jax.random.PRNGKey(0)) is m


def _cfg(cond):
    cfg = get_config(32, batch_size=8, dataset_type="seed", image_channels=3)
    cfg.arch.output_mode = "rgb"
    cfg.arch.d_base_channels = 32
    if cond == "vector":
        cfg.arch.cond_type, cfg.arch.cond_layout = "vector", condvec.make_layout(SLOTS, 32, condvec.DEFAULT_DROP)
    elif cond == "class":
        cfg.arch.cond_type, cfg.arch.num_classes = "class", 92
    return cfg


def _nparams(tree):
    return sum(x.size for x in jax.tree_util.tree_leaves(tree))


def _init(cfg, c):
    g, d = make_generator(cfg), make_discriminator(cfg)
    z = jnp.zeros((8, cfg.arch.z_dim))
    gv = g.init({"params": jax.random.PRNGKey(0)}, z, c, train=True, rng=jax.random.PRNGKey(0))
    from pixelgan.training.trainer import _dc
    dv = d.init({"params": jax.random.PRNGKey(1)}, jnp.zeros((8, 32, 32, 3)), _dc(g, c))
    return g, gv, d, dv


def test_vector_conditioning_params_and_effect():
    cfg_v = _cfg("vector")
    dim = cfg_v.arch.cond_layout[2]
    c = jax.random.normal(jax.random.PRNGKey(3), (8, dim))
    g, gv, d, dv = _init(cfg_v, c)
    _, gv0, _, dv0 = _init(_cfg("none"), None)
    total_v, total_0 = _nparams(gv["params"]) + _nparams(dv["params"]), _nparams(gv0["params"]) + _nparams(dv0["params"])
    assert (total_v - total_0) / total_0 < 0.05
    z = jax.random.normal(jax.random.PRNGKey(4), (8, cfg_v.arch.z_dim))
    a = g.apply(gv, z, c, train=False)
    b = g.apply(gv, z, c[::-1], train=False)
    assert float(jnp.abs(a - b).mean()) > 1e-4        # same z, different condition -> different sprite
    from pixelgan.training.trainer import _dc
    la = d.apply(dv, a, _dc(g, c))
    lb = d.apply(dv, a, _dc(g, jnp.zeros_like(c)))
    assert float(jnp.abs(la - lb).max()) > 1e-6       # D's projection term reads the vector


def _parquet(tmp_path):
    p = str(tmp_path / "set.parquet")
    _df(16, 4).to_parquet(p)
    return p


@pytest.mark.parametrize("mode", ["vector", "class", "none"])
def test_fast_path_trains_each_mode(tmp_path, monkeypatch, mode):
    from pixelgan.training.dataset import load_dataset
    from pixelgan.training.trainer import PixelGANTrainer
    for k in ("PPGAN_CVEC", "PPGAN_LABEL_COL", "PPGAN_CVEC_K"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("PPGAN_FAST", "1")
    path = _parquet(tmp_path)
    if mode == "vector":
        monkeypatch.setenv("PPGAN_CVEC", "palette,cluster,scalars,biome")
    elif mode == "class":
        monkeypatch.setenv("PPGAN_LABEL_COL", "cluster")
    ds = load_dataset(path=path, dataset_type="seed", image_size=32, image_channels=3, split="train")
    cfg = _cfg("none")
    if mode == "vector":
        assert ds.cond_layout[2] == 52 and ds._labels.dtype == np.float32
        cfg.arch.cond_type, cfg.arch.cond_layout = "vector", ds.cond_layout
    elif mode == "class":
        cfg.arch.cond_type, cfg.arch.num_classes = "class", 4
    tr = PixelGANTrainer(cfg, output_dir=str(tmp_path / "run"))
    tr.fit(dataset=ds, steps=4, log_every=4, sample_every=4, checkpoint_every=100)
    last = tr._fused_trace[-1]
    assert np.isfinite(float(last["g_loss"])) and np.isfinite(float(last["d_loss"]))
    assert (tmp_path / "run").exists()


def test_get_config_returns_a_copy():
    a = get_config(32); a.arch.cond_type = "vector"; a.training.batch_size = 3
    b = get_config(32)
    assert b.arch.cond_type == "none" and b.training.batch_size != 3


def test_vector_from_and_layout_json():
    lay = condvec.make_layout(SLOTS, 4, condvec.DEFAULT_DROP)
    assert condvec.layout_from_json(condvec.layout_json(lay)) == lay
    assert condvec.layout_from_json("") == ()
    v = condvec.vector_from(lay, palette=[[255, 255, 255], [0, 0, 0]], temp=1.0, tags=["volcanic"])
    assert np.allclose(v[:6], [-1, -1, -1, 1, 1, 1]) and v[24:26].sum() == 2
    assert list(v[48:]) == [1, 0, 0, 1]                  # palette + biome given, cluster + scalars dropped
    assert v[40] == 1 and v[41] == 0 and v[42 + condvec.TAGS.index("volcanic")] == 1
    assert not condvec.vector_from(lay).any()            # nothing given = the unconditional sample


def test_vector_run_checkpoint_inference_and_sweep(tmp_path, monkeypatch):
    import json, subprocess
    from pixelgan.training.dataset import load_dataset
    from pixelgan.training.trainer import PixelGANTrainer
    for k in ("PPGAN_LABEL_COL", "PPGAN_CVEC_K"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("PPGAN_FAST", "1")
    monkeypatch.setenv("PPGAN_CVEC", "palette,cluster,scalars,biome")
    df = _df(16, 4)
    df["biome"] = ["desert", "swamp"] * 8
    path = str(tmp_path / "set.parquet"); df.to_parquet(path)
    ds = load_dataset(path=path, dataset_type="seed", image_size=32, image_channels=3, split="train")
    cfg = _cfg("none")
    cfg.arch.cond_type, cfg.arch.cond_layout = "vector", ds.cond_layout
    run = tmp_path / "run"
    PixelGANTrainer(cfg, output_dir=str(run)).fit(dataset=ds, steps=4, log_every=4, sample_every=100, checkpoint_every=4)
    root = os.path.join(os.path.dirname(__file__), "..")
    env = dict(os.environ, JAX_PLATFORMS="cpu", PPGAN_CVEC="palette,cluster,scalars,biome")
    for extra in (["--cond-from", path, "--cond-row", "0,1"], ["--cond-palette", "#203010,#80c040", "--temp", "1"], []):
        r = subprocess.run([sys.executable, os.path.join(root, "scripts", "inference.py"), "--checkpoint", str(run / "checkpoints"),
                            "--channels", "3", "--n-samples", "4", "--output", str(tmp_path / "inf")] + extra,
                           env=env, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-2000:]
        assert "Condition vector" in r.stdout and (tmp_path / "inf" / "generated_seeds.png").exists()
    palj = tmp_path / "pal.json"; json.dump([[40, 40, 40], [200, 60, 60], [10, 10, 10], [90, 200, 60]], open(palj, "w"))
    r = subprocess.run([sys.executable, os.path.join(root, "scripts", "variety_sweep.py"), str(run), path, str(palj), "--until", "4"],
                       env=dict(env, PPGAN_STEPS="4"), capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    rec = json.loads((run / "variety.jsonl").read_text().splitlines()[-1])
    for key in ("within", "sep", "colours_per_sprite", "nn_gen", "nn_real", "group_acc", "group_acc_real",
                "pal_dist", "pal_dist_shuf"):
        assert key in rec and rec[key] == rec[key], key
    assert rec["group_chance"] == 0.5


def test_palette_adherence_zero_on_own_palette_and_off_when_dropped():
    from pixelgan.training.trainer import palette_adherence
    lay = condvec.make_layout(SLOTS, 4, condvec.DEFAULT_DROP)
    bg, red, blk = (40 / 127.5 - 1,) * 3, (0.8, -0.6, -0.6), (-0.95, -0.95, -0.95)
    img = np.tile(np.array(bg, np.float32), (2, 32, 32, 1))
    img[:, 8:24, 8:24] = red; img[:, 8, 8:24] = blk
    c = np.stack([condvec.vector_from(lay, palette=[[20, 20, 20], [230, 50, 50]], temp=0.5)] * 2)
    # the stored palette is the 0-255 value / 127.5 - 1; set it to the exact pixel values
    c[:, 0:6] = np.array([blk, red]).ravel()
    img, c = jnp.asarray(img), jnp.asarray(c)
    assert float(palette_adherence(img, c, lay)) < 1e-6
    wrong = c.at[:, 3:6].set(jnp.array([-0.6, 0.8, -0.6]))          # ask for green instead of red
    assert float(palette_adherence(img, wrong, lay)) > 0.5
    off = wrong.at[:, lay[1] + 0].set(0.0)                            # palette flag dropped -> no term
    assert float(palette_adherence(img, off, lay)) == 0.0
    g = jax.grad(lambda x: palette_adherence(x, wrong, lay))(img)
    assert np.isfinite(np.asarray(g)).all() and float(jnp.abs(g[:, 12, 12]).sum()) > 0
    assert float(jnp.abs(g[:, 0, 0]).sum()) == 0                       # background pixels get no gradient


def test_fast_path_logs_palette_adherence(tmp_path, monkeypatch, capsys):
    from pixelgan.training.dataset import load_dataset
    from pixelgan.training.trainer import PixelGANTrainer
    for k in ("PPGAN_LABEL_COL", "PPGAN_CVEC_K"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("PPGAN_FAST", "1"); monkeypatch.setenv("PPGAN_PAL_ADH", "1"); monkeypatch.setenv("PPGAN_PAL_SWAP", "0.5")
    monkeypatch.setenv("PPGAN_CVEC", "palette,cluster,scalars,biome")
    ds = load_dataset(path=_parquet(tmp_path), dataset_type="seed", image_size=32, image_channels=3, split="train")
    cfg = _cfg("none"); cfg.arch.cond_type, cfg.arch.cond_layout = "vector", ds.cond_layout
    tr = PixelGANTrainer(cfg, output_dir=str(tmp_path / "run"))
    tr.fit(dataset=ds, steps=4, log_every=4, sample_every=100, checkpoint_every=100)
    assert "PAL " in capsys.readouterr().out and np.isfinite(float(tr._fused_trace[-1]["pal_adh"]))


def test_palette_swap_moves_palette_and_drops_it_for_d(monkeypatch):
    from pixelgan.training.trainer import palette_swap, _pal_swap_frac
    lay = condvec.make_layout(SLOTS, 4, condvec.DEFAULT_DROP)
    c = jnp.asarray(condvec.build_matrix(_df(8, 4), SLOTS, 4))
    c = c.at[0, lay[1]].set(0).at[0, :32].set(0)                        # row 0: palette already dropped
    g, d = palette_swap(c, lay, 1.0, jax.random.PRNGKey(0))
    moved = np.asarray((d[:, lay[1]] == 0) & (c[:, lay[1]] == 1))          # swapped rows (a donor may be the row itself)
    assert not moved[0] and moved[1:].sum() >= 5                        # a donor with no palette leaves a row as is
    assert not np.asarray(jnp.any(g[~moved, :32] != c[~moved, :32]))
    assert np.allclose(g[:, 32:], c[:, 32:])                             # only the palette slot changes for G
    assert (np.asarray(d[moved][:, :32]) == 0).all() and (np.asarray(d[moved][:, lay[1]]) == 0).all()
    assert np.allclose(d[~moved], c[~moved]) and np.allclose(d[:, 32:lay[1]], c[:, 32:lay[1]])
    g0, d0 = palette_swap(c, lay, 0.0, jax.random.PRNGKey(0))
    assert g0 is c and d0 is c
    monkeypatch.setenv("PPGAN_PAL_SWAP", "0.5"); monkeypatch.delenv("PPGAN_PAL_ADH", raising=False)
    assert _pal_swap_frac() == 0.0                                       # swap needs the adherence loss
    monkeypatch.setenv("PPGAN_PAL_ADH", "10")
    assert _pal_swap_frac() == 0.5


LSLOTS = SLOTS + ("layout",)


def test_layout_feature_values():
    im = np.zeros((32, 32, 4), np.uint8)
    im[8:16, 16:24] = (255, 255, 255, 255)                               # flat block = grid cells (2..3, 4..5)
    f = condvec.layout_feature(im)
    g = f[:64].reshape(8, 8)
    assert f.shape == (65,) and f.dtype == np.float32
    assert np.allclose(g[2:4, 4:6], 0.5) and (np.delete(g.ravel(), [20, 21, 28, 29]) == -1).all()   # flat = mid shade
    sh = im.copy(); sh[8:16, 16:20, :3] = 30                             # left half darkest, right half lightest
    gs = condvec.layout_feature(sh)[:64].reshape(8, 8)
    assert np.allclose(gs[2:4, 4], 0.0) and np.allclose(gs[2:4, 5], 1.0)
    half = np.zeros((32, 32, 4), np.uint8); half[8:10, 16:20] = (255, 255, 255, 255)   # half a cell covered
    assert np.isclose(condvec.layout_feature(half)[20], -0.25)
    flat = np.zeros((32, 32, 4), np.uint8); flat[4:28, 4:28] = (200, 200, 200, 255)
    chk = flat.copy(); chk[((np.add.outer(np.arange(32) // 4, np.arange(32) // 4)) % 2 == 1)] = 0
    assert condvec.layout_feature(chk)[64] > condvec.layout_feature(flat)[64] + 0.3
    assert condvec.layout_feature(np.zeros((32, 32, 4), np.uint8))[64] == -1
    assert np.allclose(condvec.layout_feature(np.stack([im, flat]))[0], f)          # batched = per sprite
    rgb = np.full((32, 32, 3), 40, np.uint8); rgb[8:16, 16:24] = 255                # opaque render on the 40-grey bg
    assert np.allclose(condvec.layout_feature(rgb), f)


def test_layout_feature_ignores_a_shade_preserving_recolour():
    rng = np.random.default_rng(1)
    im = np.zeros((32, 32, 4), np.uint8)
    im[4:30, 8:24, :3] = rng.integers(0, 64, (26, 16, 3)) * 2           # even, so the recolour below is exact
    im[4:30, 8:24, 3] = 255
    im[4:30, 8, :3] = 20                                                 # dark outline column
    bright = im.copy()
    bright[..., :3] = im[..., :3] // 2 + 128                             # affine in luminance, shade order kept
    f, fb = condvec.layout_feature(im), condvec.layout_feature(bright)
    assert np.abs(f - fb).max() < 1e-6
    inv = im.copy(); inv[4:30, 8:24, :3] = 255 - im[4:30, 8:24, :3]
    assert np.abs(f[:64] - condvec.layout_feature(inv)[:64]).max() > 0.1   # inverted shading differs
    out = np.zeros((32, 32, 4), np.uint8); out[4:30, 8:24] = (20, 20, 20, 255)
    assert condvec.layout_feature(out)[64] > -1                          # an all-outline sprite still has edges


def test_layout_slot_offsets_and_matrix_with_or_without_column():
    lay, flag0, dim = condvec.make_layout(LSLOTS, 4, condvec.drop_probs(LSLOTS, ""))
    assert lay[:4] == condvec.make_layout(SLOTS, 4, condvec.drop_probs(SLOTS, ""))[0]   # old slots unchanged
    assert lay[4] == ("layout", 48, 113, 0.3) and (flag0, dim) == (113, 118)
    df = _df()
    m = condvec.build_matrix(df, LSLOTS, 4)
    df2 = df.copy()
    df2["layout"] = [condvec.layout_from_png(b).tolist() for b in df.image]
    assert np.array_equal(m, condvec.build_matrix(df2, LSLOTS, 4))
    assert np.array_equal(m[:, :48], condvec.build_matrix(df, SLOTS, 4)[:, :48]) and (m[:, 113:] == 1).all()
    assert m[:, 48:112].min() == -1 and m[:, 48:112].max() > -1
    v = condvec.vector_from((lay, flag0, dim), layout_of=np.asarray(df2.layout[0]))
    assert np.allclose(v[48:113], m[0, 48:113]) and list(v[113:]) == [0, 0, 0, 0, 1]
    img = np.asarray(Image.open(io.BytesIO(df.image[0])).convert("RGBA"))
    assert np.allclose(condvec.vector_from((lay, flag0, dim), layout_of=img), v)


def test_palette_swap_keeps_layout_for_g_and_d():
    from pixelgan.training.trainer import palette_swap
    lay = condvec.make_layout(LSLOTS, 4, condvec.DEFAULT_DROP)
    df = _df(8, 4)
    for i in range(8):                                                   # distinct layouts per row
        im = np.zeros((32, 32, 4), np.uint8); im[i:i + 12, 4 * i % 24:4 * i % 24 + 8] = (200, 100, 50, 255)
        b = io.BytesIO(); Image.fromarray(im, "RGBA").save(b, "PNG"); df.at[i, "image"] = b.getvalue()
    c = jnp.asarray(condvec.build_matrix(df, LSLOTS, 4))
    g, d = palette_swap(c, lay, 1.0, jax.random.PRNGKey(0))
    a, b = lay[0][4][1:3]
    assert np.array_equal(g[:, a:b], c[:, a:b]) and np.array_equal(d[:, a:b], c[:, a:b])
    assert np.array_equal(g[:, lay[1] + 4], c[:, lay[1] + 4]) and np.array_equal(d[:, lay[1] + 4], c[:, lay[1] + 4])
    assert bool(jnp.any(g[:, :32] != c[:, :32])) and bool(jnp.any(d[:, lay[1]] == 0))   # the swap did happen


def test_fast_path_layout_slot_checkpoint_and_cond_layout(tmp_path, monkeypatch):
    import subprocess
    from pixelgan.training.dataset import load_dataset
    from pixelgan.training.trainer import PixelGANTrainer
    for k in ("PPGAN_LABEL_COL", "PPGAN_CVEC_K"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("PPGAN_FAST", "1"); monkeypatch.setenv("PPGAN_PAL_ADH", "1"); monkeypatch.setenv("PPGAN_PAL_SWAP", "0.5")
    monkeypatch.setenv("PPGAN_CVEC", "palette,scalars,layout")
    path = _parquet(tmp_path)                                            # no layout column: computed from images
    ds = load_dataset(path=path, dataset_type="seed", image_size=32, image_channels=3, split="train")
    assert [s for s, *_ in ds.cond_layout[0]] == ["palette", "scalars", "layout"] and ds.cond_layout[2] == 104
    cfg = _cfg("none"); cfg.arch.cond_type, cfg.arch.cond_layout = "vector", ds.cond_layout
    run = tmp_path / "run"
    tr = PixelGANTrainer(cfg, output_dir=str(run))
    tr.fit(dataset=ds, steps=4, log_every=4, sample_every=100, checkpoint_every=4)
    last = tr._fused_trace[-1]
    assert np.isfinite(float(last["g_loss"])) and np.isfinite(float(last["d_loss"]))
    sprite = tmp_path / "s.png"; sprite.write_bytes(pd.read_parquet(path).image[3])
    root = os.path.join(os.path.dirname(__file__), "..")
    env = dict(os.environ, JAX_PLATFORMS="cpu")
    for extra in (["--cond-layout", str(sprite), "--cond-palette", "#203010,#80c040"],
                  ["--cond-from", path, "--cond-row", "0,1", "--cond-layout", str(sprite)]):
        r = subprocess.run([sys.executable, os.path.join(root, "scripts", "inference.py"), "--checkpoint", str(run / "checkpoints"),
                            "--channels", "3", "--n-samples", "4", "--output", str(tmp_path / "inf")] + extra,
                           env=env, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-2000:]
        assert "'layout'" in r.stdout and (tmp_path / "inf" / "generated_seeds.png").exists()
    palj = tmp_path / "pal.json"; palj.write_text("[[40, 40, 40], [200, 60, 60], [10, 10, 10], [90, 200, 60]]")
    r = subprocess.run([sys.executable, os.path.join(root, "scripts", "variety_sweep.py"), str(run), path, str(palj), "--until", "4"],
                       env=dict(env, PPGAN_STEPS="4"), capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]


def test_cond_layout_rejected_without_slot(tmp_path, monkeypatch):
    import subprocess
    from pixelgan.training.dataset import load_dataset
    from pixelgan.training.trainer import PixelGANTrainer
    for k in ("PPGAN_LABEL_COL", "PPGAN_CVEC_K", "PPGAN_PAL_ADH", "PPGAN_PAL_SWAP"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("PPGAN_FAST", "1"); monkeypatch.setenv("PPGAN_CVEC", "palette")
    path = _parquet(tmp_path)
    ds = load_dataset(path=path, dataset_type="seed", image_size=32, image_channels=3, split="train")
    cfg = _cfg("none"); cfg.arch.cond_type, cfg.arch.cond_layout = "vector", ds.cond_layout
    PixelGANTrainer(cfg, output_dir=str(tmp_path / "run")).fit(dataset=ds, steps=2, log_every=2, sample_every=100, checkpoint_every=2)
    sprite = tmp_path / "s.png"; sprite.write_bytes(pd.read_parquet(path).image[0])
    r = subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "..", "scripts", "inference.py"),
                        "--checkpoint", str(tmp_path / "run" / "checkpoints"), "--channels", "3", "--n-samples", "2",
                        "--output", str(tmp_path / "inf"), "--cond-layout", str(sprite)],
                       env=dict(os.environ, JAX_PLATFORMS="cpu"), capture_output=True, text=True)
    assert r.returncode != 0 and "no layout slot" in r.stderr
