"""Condition vector: auto + dataset slots in one float vector, one presence flag per slot, per-slot dropout.

Layout: [slot values in CANON order ..., one flag per enabled slot]. Enabled by PPGAN_CVEC (comma list of slot
names); PPGAN_CVEC_K sets the cluster count (default: max cluster + 1); PPGAN_CVEC_DROP overrides dropout,
"0" for none or "palette=0.5,biome=0.1".
"""
from __future__ import annotations

import json
import os

import numpy as np

CANON = ("palette", "cluster", "scalars", "biome", "layout")
DEFAULT_DROP = {"palette": 0.3, "cluster": 0.3, "scalars": 0.3, "biome": 0.2, "layout": 0.3}
TAGS = ("coastal", "volcanic", "aquatic", "underground", "fantasy", "corrupted")   # sdgen/biomes.py


def slot_sizes(k: int) -> dict:
    return {"palette": 32, "cluster": k, "scalars": 4, "biome": 2 + len(TAGS), "layout": 65}


def enabled_slots(spec: str | None = None) -> tuple:
    spec = os.environ.get("PPGAN_CVEC", "") if spec is None else spec
    want = {s.strip() for s in spec.split(",") if s.strip()}
    bad = want - set(CANON)
    if bad:
        raise ValueError(f"PPGAN_CVEC: unknown slot(s) {sorted(bad)}; known: {CANON}")
    return tuple(s for s in CANON if s in want)


def drop_probs(slots: tuple, spec: str | None = None) -> dict:
    spec = os.environ.get("PPGAN_CVEC_DROP", "") if spec is None else spec
    p = {s: DEFAULT_DROP[s] for s in slots}
    if spec.strip() == "0":
        return {s: 0.0 for s in slots}
    for kv in filter(None, (x.strip() for x in spec.split(","))):
        name, val = kv.split("=")
        p[name.strip()] = float(val)
    return p


def make_layout(slots: tuple, k: int, drops: dict) -> tuple:
    """((name, start, end, drop), ...), flag_start, total_dim. Hashable, so it can live on a flax module."""
    sizes, out, pos = slot_sizes(k), [], 0
    for s in slots:
        out.append((s, pos, pos + sizes[s], float(drops[s])))
        pos += sizes[s]
    return tuple(out), pos, pos + len(slots)


def norm_scalars(x):
    """prep.py scalars (fill, colour count, symmetry, brightness) to roughly [-1, 1]."""
    x = np.asarray(x, np.float32)
    return np.stack([x[..., 0] * 4 - 1, x[..., 1] / 4 - 1, x[..., 2] * 2 - 1, x[..., 3] * 2 - 1], -1)


def layout_feature(rgba):
    """Structure without colour: [..., 32, 32, 3|4] uint8 sprite(s) -> [..., 65]. Per pixel p = alpha * (1 + rel),
    rel = luminance rescaled to this sprite's own foreground min..max (0.5 when flat), so a recolour that keeps the
    shade order (affine in luminance) gives the same vector. Grid: 4x4 mean of p minus 1 per 8x8 cell (empty -1,
    full darkest 0, full lightest +1). Edge: mean Sobel magnitude m of p (alpha edges count, so outlines do), mapped
    clip((m - 1.45) / 0.65, -1, 1) (p3 all24: median ~0, 1st/99th pct -0.7/0.95). A sprite with no transparent pixel
    is taken as on the 40-grey background (an RGB render): pixels within 30 of it count as empty."""
    x = np.asarray(rgba, np.float32)
    rgb = x[..., :3]
    a = x[..., 3] / 255.0 if x.shape[-1] == 4 else np.ones(x.shape[:-1], np.float32)
    opaque = (a >= 1.0).all((-2, -1), keepdims=True)
    a = np.where(opaque & (np.sqrt(((rgb - 40.0) ** 2).sum(-1)) <= 30.0), 0.0, a)
    L = (rgb @ np.array([0.299, 0.587, 0.114], np.float32)) / 255.0
    fg = a > 0
    lo = np.where(fg, L, np.inf).min((-2, -1), keepdims=True)
    hi = np.where(fg, L, -np.inf).max((-2, -1), keepdims=True)
    span = hi - lo
    rel = np.where(span > 1e-6, (L - lo) / np.where(span > 1e-6, span, 1.0), 0.5)
    p = a * (1 + rel)
    lead = p.shape[:-2]
    grid = p.reshape(*lead, 8, 4, 8, 4).mean((-3, -1)).reshape(*lead, 64) - 1
    P = np.pad(p, [(0, 0)] * len(lead) + [(1, 1), (1, 1)])
    sy = P[..., :-2, :] + 2 * P[..., 1:-1, :] + P[..., 2:, :]     # vertical smooth, then x difference
    gx = sy[..., 2:] - sy[..., :-2]
    sx = P[..., :-2] + 2 * P[..., 1:-1] + P[..., 2:]              # horizontal smooth, then y difference
    gy = sx[..., 2:, :] - sx[..., :-2, :]
    edge = np.clip((np.sqrt(gx ** 2 + gy ** 2).mean((-2, -1)) - 1.45) / 0.65, -1, 1)
    return np.concatenate([grid, edge[..., None]], -1).astype(np.float32)


def layout_from_png(data) -> np.ndarray:
    """layout_feature of PNG bytes, resized to 32 nearest as the loader does."""
    from .dataset import decode_image
    return layout_feature(decode_image(bytes(data), 32, 4, normalize=False))


def vector_from(layout: tuple, palette=None, cluster=None, scalars=None, temp=None, humid=None, tags=(), layout_of=None):
    """One condition row from user values. A slot with nothing given stays dropped (zeros, flag 0); all
    slots dropped is the unconditional sample. palette: up to 8 RGB 0-255, sorted by luminance here.
    layout_of: a precomputed 65-vector or a 32x32 RGB(A) uint8 sprite."""
    lay, flag0, dim = layout
    v = np.zeros(dim, np.float32)
    for i, (s, a, b, _) in enumerate(lay):
        if s == "palette" and palette is not None:
            p = np.asarray(palette, np.float32).reshape(-1, 3)[:8]
            p = p[np.argsort(p @ np.array([0.299, 0.587, 0.114], np.float32))]
            v[a:a + 3 * len(p)] = (p / 127.5 - 1).ravel()
            v[a + 24:a + 24 + len(p)] = 1
        elif s == "cluster" and cluster is not None:
            v[a + int(cluster)] = 1
        elif s == "scalars" and scalars is not None:
            v[a:b] = norm_scalars(scalars)
        elif s == "biome" and (temp is not None or humid is not None or tags):
            v[a] = (0.5 if temp is None else temp) * 2 - 1
            v[a + 1] = (0.5 if humid is None else humid) * 2 - 1
            for t in tags:
                v[a + 2 + TAGS.index(t)] = 1
        elif s == "layout" and layout_of is not None:
            f = np.asarray(layout_of)
            v[a:b] = f.astype(np.float32).ravel() if f.ndim == 1 else layout_feature(f)
        else:
            continue
        v[flag0 + i] = 1
    return v


def layout_slots_k(layout: tuple) -> tuple:
    """(slots, cluster count) of a layout, for build_matrix."""
    lay = layout[0]
    return tuple(s for s, *_ in lay), next((b - a for s, a, b, _ in lay if s == "cluster"), 0)


def layout_json(layout: tuple) -> str:
    return json.dumps(layout)


def layout_from_json(s) -> tuple:
    """Inverse of layout_json; "" (or a checkpoint without the key) -> ()."""
    s = str(s) if s is not None else ""
    if not s or s == "[]":
        return ()
    lay, flag0, dim = json.loads(s)
    return tuple((n, int(a), int(b), float(p)) for n, a, b, p in lay), int(flag0), int(dim)


def build_matrix(df, slots: tuple, k: int) -> np.ndarray:
    """[N, total_dim] float32 from prep.py / biome columns, every flag set."""
    (lay, flag0, dim) = make_layout(slots, k, {s: 0.0 for s in slots})
    n = len(df)
    m = np.zeros((n, dim), np.float32)

    def need(*cols):
        miss = [c for c in cols if c not in df.columns]
        if miss:
            raise ValueError(f"condition slot needs column(s) {miss}; run sdgen/prep.py on this set first")

    for i, (s, a, b, _) in enumerate(lay):
        if s == "palette":
            need("palette", "palette_mask")
            m[:, a:a + 24] = np.stack(df["palette"].map(np.asarray).to_list())
            m[:, a + 24:b] = np.stack(df["palette_mask"].map(np.asarray).to_list())
        elif s == "cluster":
            need("cluster")
            c = df["cluster"].to_numpy().astype(int)
            if c.max() >= k:
                raise ValueError(f"cluster id {c.max()} >= PPGAN_CVEC_K={k}")
            m[np.arange(n), a + c] = 1.0
        elif s == "scalars":
            need("scalars")
            m[:, a:b] = norm_scalars(np.stack(df["scalars"].map(np.asarray).to_list()))
        elif s == "biome":
            need("temp", "humid", "tags")
            m[:, a] = df["temp"].to_numpy() * 2 - 1
            m[:, a + 1] = df["humid"].to_numpy() * 2 - 1
            for r, t in enumerate(df["tags"].fillna("")):
                for tag in filter(None, str(t).split(",")):
                    m[r, a + 2 + TAGS.index(tag.strip())] = 1.0
        elif s == "layout":
            if "layout" in df.columns:
                m[:, a:b] = np.stack(df["layout"].map(np.asarray).to_list())
            else:                                         # older prepped sets: from the image column
                need("image")
                from .dataset import decode_image
                m[:, a:b] = layout_feature(np.stack([decode_image(bytes(x), 32, 4, normalize=False)
                                                     for x in df["image"].to_numpy()]))
        m[:, flag0 + i] = 1.0
    return m


def dropout(cond, layout: tuple, rng):
    """Zero each slot (values and flag) per sample with its drop probability. jax, inside jit."""
    import jax
    import jax.numpy as jnp
    lay, flag0, dim = layout
    if not any(p > 0 for *_, p in lay):
        return cond
    keep = jax.random.bernoulli(rng, jnp.array([1.0 - p for *_, p in lay]), (cond.shape[0], len(lay)))
    keep = keep.astype(cond.dtype)
    segs = [jnp.repeat(keep[:, i:i + 1], b - a, 1) for i, (_, a, b, _) in enumerate(lay)]
    return cond * jnp.concatenate(segs + [keep], 1)
