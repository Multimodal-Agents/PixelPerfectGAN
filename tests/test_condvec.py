"""Condition vector (Phase 3): layout, dropout, G/D wiring, dataset + fast-path training, one-hot path intact."""
import copy, io, os, sys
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
    cfg = copy.deepcopy(get_config(32, batch_size=8, dataset_type="seed", image_channels=3))  # presets are shared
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
