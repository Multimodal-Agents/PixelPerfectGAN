"""Prep v2: turn any sprite collection into an aligned, on-style, curated 32x32 training parquet.

  python prep.py IN OUT [--k 32] [--embed auto|dino|pixel] [--clip [FRAC]] [--min-subject P]

IN is a folder of raw renders (flat light background, e.g. 512px FLUX) or an existing 32x32 parquet with an
`image` PNG column. OUT is the parquet to write. Existing columns are kept (image replaced, n_colors updated) and
palette / palette_mask / scalars / cluster / layout are added. --clip drops sprites that don't match their prompt (CLIP, per
biome/label group; needs torch and a `prompt` column, skipped without one). Rejects go to OUT.rejects.jsonl, counts to OUT.summary.json.
"""
from __future__ import annotations

import argparse, colorsys, glob, io, json, os, sys
from collections import Counter

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage
from scipy.fft import dctn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from pixelgan.training.condvec import layout_feature  # noqa: E402

SIZE, FIT, BOTTOM = 32, 28, 30      # canvas, tallest content dimension, row the content's lowest row lands on
QUANT_K = 12                        # colours kept from a raw render before the ramp snap
MAX_COLORS = 8
FILL_BOUNDS = (0.05, 0.75)
MAX_OUTLINE_GAP = 0.5               # checked edge pixels that may fail outline_ok (and get closed) before it counts as broken
DARK = 64                           # luminance (0-255) below which a pixel always counts as outline
OUTLINE_MARGIN = 30                 # else an outline pixel must be this much darker than the fill beside it
DUP_BITS = 10                       # RGB perceptual-hash distance (of 192 bits) at or under which a sprite is a duplicate
WORST_FRAC = 0.05
CLIP_DROP = 0.08                    # --clip: fraction dropped per group (0.08 on the core biome set, p3)
OUTLINE_RGB = (20, 20, 20)


def lum(rgb):
    rgb = np.asarray(rgb, np.float64)
    return rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114


# ---------------------------------------------------------------- input -> label map (k colours + background)

def raw_to_labels(a: np.ndarray):
    """Raw render -> (labels [h,w] with -1 = background, palette [n,3]) cropped to the content bbox."""
    a = a.astype(np.int32)
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    bg = np.median(border, 0)
    far = np.abs(a - bg).sum(-1) > 60
    lab, _ = ndimage.label(~far)
    edge = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
    fg = ~np.isin(lab, list(edge))
    if fg.mean() < 0.01:
        return None, None
    ys, xs = np.where(fg)
    a, fg = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1], fg[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    px = a[fg].astype(np.uint8)
    q = Image.fromarray(px[None]).quantize(QUANT_K, method=Image.Quantize.MAXCOVERAGE, kmeans=20,
                                           dither=Image.Dither.NONE)
    pal = np.array(q.getpalette()[:3 * QUANT_K]).reshape(-1, 3)
    rep = list(range(len(pal)))          # merge near-identical palette entries (as compress.py)
    for x in range(len(pal)):
        for y in range(x):
            if rep[y] == y and np.abs(pal[x] - pal[y]).sum() < 48:
                rep[x] = y
                break
    labels = np.full(fg.shape, -1, np.int64)
    labels[fg] = np.array(rep)[np.asarray(q)[0]]
    return labels, pal


def sprite_to_labels(rgba: np.ndarray):
    """Existing RGBA sprite -> (labels cropped to the content bbox, palette)."""
    m = rgba[..., 3] > 0
    if not m.any():
        return None, None
    ys, xs = np.where(m)
    rgba, m = rgba[ys.min():ys.max() + 1, xs.min():xs.max() + 1], m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    cols, inv = np.unique(rgba[..., :3][m].reshape(-1, 3), axis=0, return_inverse=True)
    labels = np.full(m.shape, -1, np.int64)
    labels[m] = inv.ravel()
    return labels, cols.astype(np.int64)


def vote_resample(labels: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Majority vote per output cell; background wins ties (as compress.py)."""
    h, w = labels.shape
    ye = np.linspace(0, h, out_h + 1)
    xe = np.linspace(0, w, out_w + 1)
    out = np.full((out_h, out_w), -1, np.int64)
    for i in range(out_h):
        y0, y1 = int(np.floor(ye[i])), max(int(np.floor(ye[i])) + 1, int(np.ceil(ye[i + 1])))
        for j in range(out_w):
            x0, x1 = int(np.floor(xe[j])), max(int(np.floor(xe[j])) + 1, int(np.ceil(xe[j + 1])))
            cell = labels[y0:y1, x0:x1].ravel()
            n_bg = int((cell < 0).sum())
            if n_bg * 2 >= cell.size:
                continue
            out[i, j] = np.bincount(cell[cell >= 0]).argmax()
    return out


def align(labels: np.ndarray, pal: np.ndarray, native: bool = False) -> np.ndarray:
    """Fit the tallest dimension to FIT px (native sprites that already fit keep their pixel grid), lowest row on
    BOTTOM, centred. Returns RGBA [SIZE,SIZE,4]."""
    h, w = labels.shape
    if native and max(h, w) <= BOTTOM:
        lab, oh, ow = labels, h, w       # already pixel art that fits: re-gridding 30->28 deletes 1px outline rows
    else:
        s = FIT / max(h, w)
        oh, ow = max(1, round(h * s)), max(1, round(w * s))
        lab = vote_resample(labels, oh, ow)
    out = np.zeros((SIZE, SIZE, 4), np.uint8)
    y0, x0 = BOTTOM + 1 - oh, (SIZE - ow) // 2
    m = lab >= 0
    blk = out[y0:y0 + oh, x0:x0 + ow]
    blk[m, :3] = pal[lab[m]]
    blk[m, 3] = 255
    return recentre(out)


def recentre(img: np.ndarray) -> np.ndarray:
    """Shift so the lowest content row is BOTTOM and the content bbox is horizontally centred."""
    m = img[..., 3] > 0
    if not m.any():
        return img
    ys, xs = np.where(m)
    dy = BOTTOM - ys.max()
    dx = (SIZE - (xs.max() - xs.min() + 1)) // 2 - xs.min()
    out = np.zeros_like(img)
    out[ys + dy, xs + dx] = img[ys, xs]
    return out


# ---------------------------------------------------------------- style

def ramp_snap(img: np.ndarray) -> np.ndarray:
    """Group colours by hue (greys and near-blacks as one group) and cut each group to at most 3 shades."""
    m = img[..., 3] > 0
    cols, inv, cnt = np.unique(img[..., :3][m], axis=0, return_inverse=True, return_counts=True)
    hsv = np.array([colorsys.rgb_to_hsv(*(c / 255.0)) for c in cols])
    groups: list[list[int]] = []
    ghue: list[float] = []
    for i in np.argsort(hsv[:, 0]):
        if hsv[i, 1] < 0.18 or hsv[i, 2] < 0.15:
            continue
        for g, hh in enumerate(ghue):
            d = abs(hsv[i, 0] - hh)
            if min(d, 1 - d) * 360 < 22:
                groups[g].append(i)
                break
        else:
            groups.append([i]); ghue.append(hsv[i, 0])
    groups.append([i for i in range(len(cols)) if hsv[i, 2] < 0.15])                      # near-blacks
    groups.append([i for i in range(len(cols)) if hsv[i, 1] < 0.18 and hsv[i, 2] >= 0.15])  # greys
    new = cols.astype(np.float64).copy()
    for g in groups:
        if len(g) <= 3:
            continue
        g = np.array(g)
        L, wts = lum(cols[g]), cnt[g].astype(np.float64)
        cent = np.quantile(L, [0.15, 0.5, 0.85])
        for _ in range(20):
            a = np.abs(L[:, None] - cent[None]).argmin(1)
            cent = np.array([np.average(L[a == k], weights=wts[a == k]) if (a == k).any() else cent[k] for k in range(3)])
        for k in range(3):
            sel = g[a == k]
            if sel.size:
                new[sel] = np.average(cols[sel].astype(np.float64), axis=0, weights=cnt[sel])
    out = img.copy()
    out[..., :3][m] = np.rint(new[inv.ravel()]).astype(np.uint8)
    return out


def _nbrs(img, y, x, diag):
    off = [(-1, 0), (1, 0), (0, -1), (0, 1)] + ([(-1, -1), (-1, 1), (1, -1), (1, 1)] if diag else [])
    out = []
    for dy, dx in off:
        yy, xx = y + dy, x + dx
        out.append(tuple(img[yy, xx]) if 0 <= yy < SIZE and 0 <= xx < SIZE else (0, 0, 0, 0))
    return out


def clean_lone(img: np.ndarray) -> tuple[np.ndarray, int]:
    """Remove floating specks, fill 1px holes, absorb low-contrast single pixels (quantization speckle).
    High-contrast single pixels (eyes, flower centres) are kept: that's deliberate detail."""
    out, n = img.copy(), 0
    for y in range(SIZE):
        for x in range(SIZE):
            p = tuple(img[y, x])
            n4, n8 = _nbrs(img, y, x, False), _nbrs(img, y, x, True)
            if p[3] == 0:
                if all(q[3] > 0 for q in n4):
                    out[y, x] = Counter(n4).most_common(1)[0][0]; n += 1
                continue
            if all(q[3] == 0 for q in n8):
                out[y, x] = 0; n += 1
                continue
            if any(q == p for q in n4):
                continue
            maj = Counter(q for q in n8 if q[3] > 0).most_common(1)[0][0]
            if abs(lum(p[:3]) - lum(maj[:3])) < 40:
                out[y, x] = maj; n += 1
    return out, n


def boundary(m: np.ndarray) -> np.ndarray:
    p = np.pad(m, 1)
    inner = p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    return m & ~inner


def outline_ok(img: np.ndarray, b: np.ndarray, m: np.ndarray) -> np.ndarray:
    """(checked, ok) over boundary pixels. ok: near-black, or clearly darker than the brightest interior
    8-neighbour, so coloured (selout) outlines pass. Pixels with no interior neighbour (1-2px stems, blades,
    tips) aren't checked: thin parts are routinely drawn without an outline."""
    L = lum(img[..., :3])
    inner = m & ~b
    Li = np.where(inner, L, -1.0)
    p = np.pad(Li, 1, constant_values=-1.0)
    ref = np.max([p[1 + dy:SIZE + 1 + dy, 1 + dx:SIZE + 1 + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                  if dy or dx], 0)
    checked = b & (ref >= 0)
    return checked, checked & ((L < DARK) | (L <= ref - OUTLINE_MARGIN))


def close_outline(img: np.ndarray) -> tuple[np.ndarray, float]:
    """Recolour silhouette pixels that aren't outline to the nearest outline pixel's colour (keeps selout).
    Returns (img, gap fraction before closing)."""
    m = img[..., 3] > 0
    b = boundary(m)
    checked, ok = outline_ok(img, b, m)
    gaps = checked & ~ok
    gap = float(gaps.sum() / max(checked.sum(), 1))
    out = img.copy()
    if gaps.any():
        if ok.any():
            _, (iy, ix) = ndimage.distance_transform_edt(~ok, return_indices=True)
            out[gaps, :3] = img[iy[gaps], ix[gaps], :3]
        else:
            out[gaps, :3] = OUTLINE_RGB
    return out, gap


def fragmentation(img: np.ndarray) -> float:
    """Same-colour 4-connected components of size <= 2, per content pixel."""
    m = img[..., 3] > 0
    key = (img[..., 0].astype(np.int64) << 16) | (img[..., 1].astype(np.int64) << 8) | img[..., 2]
    small = 0
    for c in np.unique(key[m]):
        lab, n = ndimage.label(m & (key == c))
        if n:
            small += int((np.bincount(lab.ravel())[1:] <= 2).sum())
    return small / max(m.sum(), 1)


# ---------------------------------------------------------------- features

def palette_feature(img: np.ndarray):
    m = img[..., 3] > 0
    cols = np.unique(img[..., :3][m], axis=0)
    cols = cols[np.argsort(lum(cols))][:MAX_COLORS]
    pal = np.zeros((MAX_COLORS, 3), np.float32)
    pal[:len(cols)] = cols / 127.5 - 1.0
    mask = np.zeros(MAX_COLORS, np.float32)
    mask[:len(cols)] = 1
    return pal.ravel().tolist(), mask.tolist()


def scalars(img: np.ndarray) -> list[float]:
    """fill fraction, colour count, left/right symmetry, mean brightness (0-1)."""
    m = img[..., 3] > 0
    ncol = len(np.unique(img[..., :3][m], axis=0))
    xs = np.where(m.any(0))[0]
    crop = img[:, xs.min():xs.max() + 1]
    flip = crop[:, ::-1]
    cm = (crop[..., 3] > 0) | (flip[..., 3] > 0)
    sym = float((crop[cm] == flip[cm]).all(-1).mean())
    return [float(m.mean()), float(ncol), sym, float(lum(img[..., :3][m]).mean() / 255.0)]


def phash_rgb(img: np.ndarray) -> np.ndarray:
    """64-bit DCT hash per RGB channel on a grey background: recolours of one shape stay distinct."""
    a = img[..., 3:4] / 255.0
    rgb = img[..., :3] * a + 128 * (1 - a)
    bits = []
    for c in range(3):
        d = dctn(rgb[..., c], norm="ortho")[:8, :8].ravel()[1:]
        d = np.concatenate([[0.0], d])
        bits.append(d > np.median(d[1:]))
    return np.concatenate(bits)


def pixel_embed(imgs: list[np.ndarray]) -> np.ndarray:
    X = []
    for im in imgs:
        a = im[..., 3:4] / 255.0
        rgb = (im[..., :3] * a + 128 * (1 - a)) / 255.0
        small = rgb.reshape(16, 2, 16, 2, 3).mean((1, 3))
        X.append(np.concatenate([small.ravel(), a.reshape(16, 2, 16, 2).mean((1, 3)).ravel()]))
    X = np.array(X)
    X -= X.mean(0)
    u, s, _ = np.linalg.svd(X, full_matrices=False)
    return u[:, :64] * s[:64]


def dino_embed(imgs: list[np.ndarray]) -> np.ndarray:
    import torch
    from transformers import AutoImageProcessor, AutoModel
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    proc = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
    model = AutoModel.from_pretrained("facebook/dinov2-small").to(dev).eval()
    out = []
    for i in range(0, len(imgs), 64):
        batch = []
        for im in imgs[i:i + 64]:
            a = im[..., 3:4] / 255.0
            rgb = (im[..., :3] * a + 128 * (1 - a)).astype(np.uint8)
            batch.append(Image.fromarray(rgb).resize((224, 224), Image.NEAREST))
        with torch.no_grad():
            t = proc(images=batch, return_tensors="pt", do_resize=False, do_center_crop=False).to(dev)
            out.append(model(**t).pooler_output.float().cpu().numpy())
    e = np.concatenate(out)
    return e / np.linalg.norm(e, axis=1, keepdims=True)


def kmeans(X: np.ndarray, k: int, seed: int = 0, iters: int = 50) -> np.ndarray:
    rng = np.random.default_rng(seed)
    k = min(k, len(X))
    C = [X[rng.integers(len(X))]]
    for _ in range(1, k):                # k-means++
        d = np.min(((X[:, None] - np.array(C)[None]) ** 2).sum(-1), 1)
        C.append(X[rng.choice(len(X), p=d / d.sum()) if d.sum() > 0 else rng.integers(len(X))])
    C = np.array(C)
    for _ in range(iters):
        a = ((X[:, None] - C[None]) ** 2).sum(-1).argmin(1)
        newC = np.array([X[a == j].mean(0) if (a == j).any() else C[j] for j in range(k)])
        if np.allclose(newC, C):
            break
        C = newC
    return a


# ---------------------------------------------------------------- pipeline

def prep_one(labels, pal, native=False):
    """Label map -> (sprite, metrics) or (None, reason)."""
    if labels is None:
        return None, "empty"
    img = align(labels, pal, native)
    img = ramp_snap(img)
    img, n_lone = clean_lone(img)
    img = recentre(img)
    if not (img[..., 3] > 0).any():
        return None, "empty"
    img, gap = close_outline(img)
    m = img[..., 3] > 0
    fill = float(m.mean())
    ncol = len(np.unique(img[..., :3][m], axis=0))
    met = {"fill": fill, "n_colors": ncol, "outline_gap": gap, "lone_frac": n_lone / max(m.sum(), 1),
           "frag": fragmentation(img)}
    if not FILL_BOUNDS[0] <= fill <= FILL_BOUNDS[1]:
        return None, "coverage"
    if ncol > MAX_COLORS:
        return None, "too_many_colors"
    if gap > MAX_OUTLINE_GAP:
        return None, "broken_outline"
    return img, met


def load_items(src: str):
    """Yield (row dict of kept columns, labels, palette, native)."""
    if src.endswith(".parquet"):
        df = pd.read_parquet(src)
        for _, r in df.iterrows():
            rgba = np.asarray(Image.open(io.BytesIO(r["image"])).convert("RGBA"))
            yield dict(r), *sprite_to_labels(rgba), True
        return
    meta = {}
    mp = os.path.join(os.path.dirname(src.rstrip("/")), "meta.jsonl")
    if os.path.exists(mp):
        for l in open(mp):
            d = json.loads(l); meta[d["i"]] = d
    for i, p in enumerate(sorted(glob.glob(os.path.join(src, "*.png")))):
        stem = os.path.basename(p)[:-4]
        seed = int(stem) if stem.isdigit() else i
        row = {"seed": seed, "prompt": meta.get(seed, {}).get("prompt", ""), "source": os.path.basename(p)}
        yield row, *raw_to_labels(np.asarray(Image.open(p).convert("RGB"))), False


NEGATIVES = ("an empty pot", "an animal face")


def _clip_img(img):
    a = img[..., 3:4] / 255.0
    rgb = (img[..., :3] * a + 255 * (1 - a)).astype(np.uint8)   # renders were on white
    return Image.fromarray(rgb).resize((224, 224), Image.NEAREST)


def _feats(x):
    """CLIP get_*_features: a tensor in transformers 4, a ModelOutput whose pooler_output is the projected
    embedding in transformers 5."""
    return x if hasattr(x, "float") else x.pooler_output


def clip_scores(imgs, prompts, subjects):
    """CLIP (ViT-B/32) cosine of each sprite with its prompt, and P(subject) in a zero-shot vs NEGATIVES.
    subjects may hold None (no subject column): that sprite's P(subject) is NaN."""
    import torch
    from transformers import CLIPModel, CLIPProcessor
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    name = "openai/clip-vit-base-patch32"
    model, proc = CLIPModel.from_pretrained(name).to(dev).eval(), CLIPProcessor.from_pretrained(name)

    def text(t):
        with torch.no_grad():
            x = proc(text=list(t), return_tensors="pt", padding=True, truncation=True).to(dev)
            e = _feats(model.get_text_features(**x))
        return torch.nn.functional.normalize(e.float(), dim=-1)

    sims, psub = [], []
    neg = text([f"pixel art of {n}" for n in NEGATIVES])
    for i in range(0, len(imgs), 64):
        with torch.no_grad():
            x = proc(images=[_clip_img(im) for im in imgs[i:i + 64]], return_tensors="pt").to(dev)
            ie = torch.nn.functional.normalize(_feats(model.get_image_features(**x)).float(), dim=-1)
        te = text(prompts[i:i + 64])                     # long prompts truncate at 77 tokens; the subject leads
        sims += (ie * te).sum(-1).cpu().tolist()
        for j, s in enumerate(subjects[i:i + 64]):
            if s is None:
                psub.append(float("nan"))
                continue
            t = torch.cat([text([f"pixel art of a {s}"]), neg])
            p = (100 * ie[j:j + 1] @ t.T).softmax(-1)[0, 0]
            psub.append(float(p))
    return np.array(sims), np.array(psub)


def clip_filter(kept, drop=CLIP_DROP, group_col=None, subject_col=None, min_subject=0.0):
    """Split kept [(row, img, met)] into (kept, rejects). No `prompt` column -> no-op.
    Drops the lowest `drop` per group by the mean rank of prompt similarity and P(subject). min_subject > 0 also
    rejects P(subject) below it first; off by default, since at 32x32 CLIP scores most potted plants as "an empty pot"."""
    if not kept or "prompt" not in kept[0][0]:
        return kept, []
    rows = [r for r, _, _ in kept]
    if group_col is None:
        group_col = next((c for c in ("biome", "label", "cluster") if c in rows[0]), None)
    if subject_col is None:
        subject_col = "plant" if "plant" in rows[0] else None
    subs = [str(r[subject_col]) if subject_col else None for r in rows]
    sim, psub = clip_scores([img for _, img, _ in kept], [str(r["prompt"]) for r in rows], subs)
    rej, alive = [], np.ones(len(kept), bool)
    for i, p in enumerate(psub):
        if p == p and p < min_subject:
            alive[i] = False
            rej.append({"seed": int(rows[i].get("seed", -1)), "reason": "no_subject", "p_subject": float(p)})
    groups = np.array([str(r.get(group_col)) if group_col else "" for r in rows])
    for g in np.unique(groups):
        idx = np.where((groups == g) & alive)[0]
        if len(idx) < 2:
            continue
        ranks = [np.argsort(np.argsort(sim[idx]))]
        if not np.isnan(psub[idx]).any():
            ranks.append(np.argsort(np.argsort(psub[idx])))
        score = np.mean(ranks, 0)
        for j in idx[np.argsort(score)[:int(round(drop * len(idx)))]]:
            alive[j] = False
            rej.append({"seed": int(rows[j].get("seed", -1)), "reason": "prompt_mismatch", "group": str(g),
                        "clip_sim": float(sim[j]), "p_subject": float(psub[j])})
    return [kv for kv, a in zip(kept, alive) if a], rej


def png(img):
    b = io.BytesIO()
    Image.fromarray(img, "RGBA").save(b, "PNG")
    return b.getvalue()


def run(src, out, k=32, embed="auto", worst=WORST_FRAC, dup_bits=DUP_BITS, log=print, clip=0.0, min_subject=0.0):
    kept, rejects = [], []
    for row, labels, pal, native in load_items(src):
        img, info = prep_one(labels, pal, native)
        if img is None:
            rejects.append({"seed": int(row.get("seed", -1)), "reason": info})
        else:
            kept.append((row, img, info))
    if clip > 0:
        kept, rj = clip_filter(kept, drop=clip, min_subject=min_subject)
        rejects += rj
    # near-duplicates, first occurrence wins
    if kept:
        H = np.array([phash_rgb(img) for _, img, _ in kept])
        alive = np.ones(len(kept), bool)
        for i in range(len(kept)):
            if not alive[i]:
                continue
            d = (H[i + 1:] != H[i]).sum(1)
            dup = np.where(alive[i + 1:] & (d <= dup_bits))[0] + i + 1
            for j in dup:
                rejects.append({"seed": int(kept[j][0].get("seed", -1)), "reason": "duplicate",
                                "of": int(kept[i][0].get("seed", -1)), "dist": int(d[j - i - 1])})
            alive[dup] = False
        kept = [kv for kv, a in zip(kept, alive) if a]
    # worst WORST_FRAC by style score: mean rank of outline gap, lone fraction, fragmentation
    if kept and worst > 0:
        M = np.array([[m["outline_gap"], m["lone_frac"], m["frag"]] for _, _, m in kept])
        score = np.mean([np.argsort(np.argsort(M[:, c])) for c in range(3)], 0) / max(len(kept) - 1, 1)
        n_bad = int(round(worst * len(kept)))
        bad = set(np.argsort(-score)[:n_bad].tolist())
        for i in sorted(bad):
            rejects.append({"seed": int(kept[i][0].get("seed", -1)), "reason": "style_score",
                            "score": float(score[i])})
        kept = [kv for i, kv in enumerate(kept) if i not in bad]
    imgs = [img for _, img, _ in kept]
    if embed == "auto":
        try:
            import torch, transformers  # noqa: F401
            embed = "dino"
        except ImportError:
            embed = "pixel"
    E = (dino_embed(imgs) if embed == "dino" else pixel_embed(imgs)) if len(imgs) > 1 else np.zeros((len(imgs), 1))
    clusters = kmeans(E, k) if len(imgs) > 1 else np.zeros(len(imgs), int)
    rows = []
    for (row, img, met), c in zip(kept, clusters):
        pf, pm = palette_feature(img)
        r = dict(row)
        r.update({"image": png(img), "n_colors": met["n_colors"], "palette": pf, "palette_mask": pm,
                  "scalars": scalars(img), "cluster": int(c), "layout": layout_feature(img).tolist()})
        rows.append(r)
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    df.to_parquet(out, index=False)
    base = out[:-8] if out.endswith(".parquet") else out
    with open(base + ".rejects.jsonl", "w") as fh:
        for r in rejects:
            fh.write(json.dumps(r) + "\n")
    summary = {"kept": len(df), "rejected": len(rejects), "embed": embed, "k": int(min(k, max(len(imgs), 1))),
               "by_reason": dict(Counter(r["reason"] for r in rejects))}
    json.dump(summary, open(base + ".summary.json", "w"), indent=1)
    log(json.dumps(summary))
    return df, rejects, summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src", help="folder of raw renders, or a 32x32 parquet with an image column")
    ap.add_argument("out", help="output parquet")
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--embed", choices=["auto", "dino", "pixel"], default="auto")
    ap.add_argument("--worst", type=float, default=WORST_FRAC, help="fraction rejected by style score")
    ap.add_argument("--clip", type=float, nargs="?", const=CLIP_DROP, default=0.0,
                    help=f"prompt-match filter (needs torch + a prompt column): drop this fraction per group, default {CLIP_DROP}")
    ap.add_argument("--min-subject", type=float, default=float(os.environ.get("PPGAN_MIN_SUBJECT", 0)),
                    help="with --clip, also reject P(subject) below this (absolute cut, off by default)")
    a = ap.parse_args()
    run(a.src, a.out, a.k, a.embed, a.worst, clip=a.clip, min_subject=a.min_subject)
    sys.exit(0)
