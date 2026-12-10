"""Score every checkpoint of a run for best-checkpoint selection; appends to <run>/variety.jsonl.

usage: variety_sweep.py <run_dir> <parquet> <palette.json> [--until STEP]
env: PPGAN_COND (class runs) or PPGAN_CVEC [+ PPGAN_CVEC_K] (condition-vector runs, the same values as training),
PPGAN_CH (3|4), PPGAN_BG_D (30), PPGAN_STEPS, PPGAN_PARAMS_KEY, PPGAN_SWEEP_OUT. The output mode (rgb or shade_rank) is
read from the run's first checkpoint, else PPGAN_OUTPUT_MODE.
Silhouette metrics after global-palette snap + keep-largest-component (as class_grid.py): class runs score the 8
most common labels x 32 seeds, unconditional runs 256 seeds. Vector runs score up to 10 groups (biome, else
cluster) x 32 seeds, each seed conditioned on a real row of its group, and add memorisation and adherence:
  nn_gen / nn_real    mean L1 to the nearest real sprite (gen) vs real-to-other-real; gen << real = copying
  pal_dist / _shuf    mean RGB distance of generated pixels to the nearest requested palette colour, vs the same
                      against another row's palette (chance)
  group_acc / _real   nearest-centroid recovery of the requested group from real-sprite features (chance 1/G)
Waits for new checkpoints until STEP is scored.
"""
import io
import json
import os
import pickle
import sys
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

from pixelgan.models.generator import make_generator
from pixelgan.models.palette_head import shade_rank_rgb
from pixelgan.training import condvec
from pixelgan.training.dataset import decode_image
from pixelgan.utils.config import get_config

run, pq, palj = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
until = int(sys.argv[sys.argv.index("--until") + 1]) if "--until" in sys.argv else None
CH = int(os.environ.get("PPGAN_CH", "3"))
BG_D = float(os.environ.get("PPGAN_BG_D", "30"))
pal = jnp.asarray(json.load(open(palj)), jnp.float32)
cfg = get_config(32)
_first = sorted((run / "checkpoints").glob("step_*/checkpoint.pkl"))
_ck0 = pickle.load(open(_first[0], "rb")) if _first else {}
MODE = str(_ck0.get("output_mode", os.environ.get("PPGAN_OUTPUT_MODE", "rgb")))
cfg.arch.output_mode = MODE
cfg.arch.image_channels = CH
df = pd.read_parquet(pq)
VEC = bool(os.environ.get("PPGAN_CVEC"))
UNCOND = not os.environ.get("PPGAN_COND") and not VEC
if VEC:
    slots = condvec.enabled_slots()
    K = int(os.environ.get("PPGAN_CVEC_K", 0)) or (int(df["cluster"].max()) + 1 if "cluster" in slots else 0)
    cfg.arch.cond_type, cfg.arch.cond_layout = "vector", condvec.make_layout(slots, K, condvec.drop_probs(slots))
    M = condvec.build_matrix(df, slots, K)
    gcol = "biome" if "biome" in df.columns else "cluster"
elif not UNCOND:
    cfg.arch.cond_type = "class"
    cfg.arch.num_classes = int(os.environ["PPGAN_COND"])
G = make_generator(cfg)
if MODE == "shade_rank":
    G = G.clone(shade_palblind=bool(_ck0.get("shade_palblind", os.environ.get("PPGAN_SHADE_RANK_PALBLIND", "1") == "1")))
SEEDS = 256 if UNCOND else 32
z = jnp.stack([jax.random.normal(jax.random.PRNGKey(1000 + s), (cfg.arch.z_dim,)) for s in range(SEEDS)])


@jax.jit
def gen(params, ema, c, fallback):
    o = G.apply({"params": params, "ema": ema}, z, None if UNCOND else c, None, train = False, rng = None, truncation_psi = 1.0, mutable = False)
    if MODE == "shade_rank":
        o = shade_rank_rgb(o, c, cfg.arch.cond_layout, 1.0, fallback)[1]
    rgb = (o[..., :3] + 1.0) * 127.5
    d = jnp.sum((rgb[..., None, :] - pal) ** 2, -1).at[..., 0].set(jnp.inf)
    t = o[..., 3] < 0 if CH == 4 else jnp.sqrt(jnp.sum((rgb - 40.0) ** 2, -1)) < BG_D
    return jnp.where(t, 0, jnp.argmin(d, -1)), rgb


def keep_main(m):
    lab, n = ndimage.label(m, structure = np.ones((3, 3)))
    if n <= 1:
        return m
    return lab == (np.argmax(ndimage.sum(m, lab, range(1, n + 1))) + 1)


def sil(b):
    a = np.array(Image.open(io.BytesIO(bytes(b))).convert("RGBA").resize((32, 32), Image.NEAREST))
    return (a[..., 3] >= 128).astype(np.float32)


def pairdiv(m):
    f = m.reshape(len(m), -1)
    d = np.abs(f[:, None] - f[None]).mean(-1)
    return float(d[np.triu_indices(len(f), 1)].mean())


def sep(ms):
    return float(np.mean([np.abs(ms[i] - ms[j]).mean() for i in range(len(ms)) for j in range(i + 1, len(ms))]))


def feat(rgb):
    """[n,32,32,3] 0-255 on the 40-grey background -> 8x8 pooled colour + layout features."""
    return (rgb.reshape(len(rgb), 8, 4, 8, 4, 3).mean((2, 4)) / 255.0).reshape(len(rgb), -1)


def real_rgb(rows):
    return np.stack([(decode_image(bytes(b), 32, 3) + 1.0) * 127.5 for b in df["image"].to_numpy()[rows]])


def nn_dist(a, b, exclude_self=False):
    """mean over a of the L1 (per pixel, 0-1) to its nearest b."""
    A, B = a.reshape(len(a), -1) / 255.0, b.reshape(len(b), -1) / 255.0
    d = np.abs(A[:, None] - B[None]).mean(-1)
    if exclude_self:
        d[d == 0] = np.inf
    return float(d.min(1).mean())


def palette_dist(rgb, mask, rows):
    """mean distance of fg pixels to the nearest colour of each row's requested palette (0-255 RGB)."""
    lay = dict((s, (a, b)) for s, a, b, _ in cfg.arch.cond_layout[0])
    a = lay["palette"][0]
    out = []
    for x, m, r in zip(rgb, mask, rows):
        req = (M[r, a:a + 24].reshape(8, 3) + 1) * 127.5
        req = req[M[r, a + 24:a + 32] > 0]
        px = x[m > 0]
        if len(req) and len(px):
            out.append(np.sqrt(((px[:, None] - req[None]) ** 2).sum(-1)).min(1).mean())
    return float(np.mean(out)) if out else float("nan")


rng = np.random.default_rng(0)
if UNCOND:  # overall silhouette diversity over 256 random real
    pick = rng.choice(len(df), 256, replace = False)
    classes = ["all"]
    real = {"all": np.stack([sil(b) for b in df["image"].to_numpy()[pick]])}
elif VEC:
    classes = list(df[gcol].value_counts().index[:10])
    rows = {c: rng.choice(np.where(df[gcol].to_numpy() == c)[0], SEEDS) for c in classes}
    shuf = {c: rng.choice(len(df), SEEDS) for c in classes}
    real = {c: np.stack([sil(b) for b in df["image"].to_numpy()[rows[c]]]) for c in classes}
    pool = rng.choice(len(df), min(2000, len(df)), replace = False)
    pool_rgb = real_rgb(pool)
    cent = {}
    for c in classes:
        idx = np.where(df[gcol].to_numpy() == c)[0]
        cent[c] = feat(real_rgb(rng.choice(idx, min(300, len(idx)), replace = False))).mean(0)
    C = np.stack([cent[c] for c in classes])

    def group_acc(rgb_by_class):
        hit = [np.mean(np.argmin(((feat(x)[:, None] - C[None]) ** 2).sum(-1), 1) == i)
               for i, x in enumerate(rgb_by_class)]
        return float(np.mean(hit))
    real_by = [real_rgb(rows[c]) for c in classes]
    vec_real = {"nn_real": float(np.mean([nn_dist(r, pool_rgb, exclude_self = True) for r in real_by])),
                "group_acc_real": group_acc(real_by), "n_groups": len(classes)}
else:
    classes = list(df["label"].value_counts().index[:8]) if "label" in df.columns else ["all"]
    real = {c: np.stack([sil(b) for b in df[df["label"] == c]["image"]]) for c in classes}
real_res = {"sep": sep([real[c].mean(0) for c in classes]) if len(classes) > 1 else 0.0, "within": float(np.mean([pairdiv(real[c]) for c in classes]))}
if VEC:
    real_res.update(vec_real)
out = run / os.environ.get("PPGAN_SWEEP_OUT", "variety.jsonl")
done = set()
if out.exists():
    done = {json.loads(l)["step"] for l in out.read_text().splitlines() if l.strip()}
print("real", real_res, flush = True)
while True:
    cks = sorted((run / "checkpoints").glob("step_*"))
    only = {int(x) for x in os.environ.get("PPGAN_STEPS", "").split(",") if x}
    todo = [c for c in cks if int(c.name[5:]) not in done and (c / "checkpoint.pkl").exists() and (not only or int(c.name[5:]) in only)]
    for c in todo:
        step = int(c.name[5:])
        time.sleep(3)  # let the writer finish
        ck = pickle.load(open(c / "checkpoint.pkl", "rb"))
        pk = os.environ.get("PPGAN_PARAMS_KEY", "g_ema_params")  # g_params = raw G
        params = jax.tree_util.tree_map(jnp.asarray, ck[pk]); ema = jax.tree_util.tree_map(jnp.asarray, ck["g_ema_vars"])
        means, within, speck, cols, gen_rgb, pd_, pds = [], [], [], [], [], [], []
        for cl in classes:
            if UNCOND:
                c_in = jnp.zeros((SEEDS,), jnp.int32)
            elif VEC:
                c_in = jnp.asarray(M[rows[cl]])
            else:
                c_in = jnp.full((SEEDS,), cl, jnp.int32)
            fb = ck.get("shade_fallback")
            idx, rgb = (np.asarray(x) for x in gen(params, ema, c_in, None if fb is None else jnp.asarray(fb)))
            m = np.stack([keep_main(i > 0) for i in idx]).astype(np.float32)
            raw_m = (idx > 0)
            speck.append(float(np.mean([(r.sum() - k.sum()) / max(1, r.sum()) for r, k in zip(raw_m, m)])))
            cols.append(float(np.mean([len(np.unique(i[k > 0])) for i, k in zip(idx, m)])))
            means.append(m.mean(0)); within.append(pairdiv(m))
            if VEC:
                gen_rgb.append(np.where(m[..., None] > 0, np.clip(rgb, 0, 255), 40.0))
                if "palette" in slots:
                    pd_.append(palette_dist(rgb, m, rows[cl])); pds.append(palette_dist(rgb, m, shuf[cl]))
        rec = {"step": step, "sep": sep(means) if len(means) > 1 else 0.0, "within": float(np.mean(within)), "speckle_before_cleanup": float(np.mean(speck)),
               "colours_per_sprite": float(np.mean(cols)), "ada_p": float(ck.get("ada_p", -1)), "real_sep": real_res["sep"], "real_within": real_res["within"]}
        if VEC:
            rec.update({"nn_gen": float(np.mean([nn_dist(x, pool_rgb) for x in gen_rgb])), "nn_real": real_res["nn_real"],
                        "group_acc": group_acc(gen_rgb), "group_acc_real": real_res["group_acc_real"],
                        "group_chance": 1.0 / len(classes)})
            if pd_:
                rec.update({"pal_dist": float(np.nanmean(pd_)), "pal_dist_shuf": float(np.nanmean(pds))})
        with open(out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush = True)
        done.add(step)
    if (until is not None and until in done) or (only and only <= done):
        break
    time.sleep(30)
