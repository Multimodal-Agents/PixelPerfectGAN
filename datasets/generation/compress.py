"""Snap FLUX pixel-art renders to true SIZE x SIZE sprites: bg -> transparent, <=K exact colours, majority vote per cell."""
import io, json, sys, glob, os
import numpy as np, pandas as pd
from PIL import Image
from scipy import ndimage
SIZE, K = 32, 6
meta = {}

def snap(path):
    a = np.asarray(Image.open(path).convert("RGB")).astype(np.int32)
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    bg = np.median(border, 0)
    far = np.abs(a - bg).sum(-1) > 60
    lab, _ = ndimage.label(~far)
    edge = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
    bgm = np.isin(lab, list(edge))
    fg = ~bgm
    if fg.mean() < 0.03: return None, "empty"
    ys, xs = np.where(fg)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    side = int(max(y1 - y0, x1 - x0) * 1.08) + 1
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    canvas = np.zeros((side, side, 3), np.int32); cm = np.zeros((side, side), bool)
    sy, sx = cy - side // 2, cx - side // 2
    for yy in range(side):
        y = sy + yy
        if 0 <= y < a.shape[0]:
            xa, xb = max(sx, 0), min(sx + side, a.shape[1])
            canvas[yy, xa - sx:xb - sx] = a[y, xa:xb]; cm[yy, xa - sx:xb - sx] = fg[y, xa:xb]
    px = canvas[cm].astype(np.uint8)
    q = Image.fromarray(px[None]).quantize(K, method=Image.Quantize.MAXCOVERAGE, kmeans=20, dither=Image.Dither.NONE)
    pal = np.array(q.getpalette()[:3 * K]).reshape(-1, 3)
    rep = list(range(len(pal)))
    for x in range(len(pal)):
        for y in range(x):
            if rep[y] == y and np.abs(pal[x] - pal[y]).sum() < 48: rep[x] = y; break
    labels = np.full((side, side), K, np.int64); labels[cm] = np.array(rep)[np.asarray(q)[0]]
    edges = np.linspace(0, side, SIZE + 1).astype(int)
    out = np.zeros((SIZE, SIZE, 4), np.uint8)
    for i in range(SIZE):
        for j in range(SIZE):
            cell = labels[edges[i]:edges[i + 1], edges[j]:edges[j + 1]].ravel()
            if cell.size == 0: continue
            c = np.bincount(cell, minlength=K + 1)
            if c[K] * 2 >= cell.size: continue
            out[i, j, :3] = pal[np.argmax(c[:K])]; out[i, j, 3] = 255
    vis = out[..., 3] > 0
    ncol = len({tuple(p) for p in out[vis][:, :3]})
    if not (0.08 < vis.mean() < 0.92) or ncol < 2: return None, "reject"
    return out, ncol

def main():
    global SIZE, K
    RAW, OUT, SIZE, K = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    mp = os.path.join(os.path.dirname(RAW.rstrip("/")), "meta.jsonl")
    if os.path.exists(mp):
        for l in open(mp): d = json.loads(l); meta[d["i"]] = d
    rows, stats = [], {"empty": 0, "reject": 0}
    for p in sorted(glob.glob(f"{RAW}/*.png")):
        sprite, info = snap(p)
        if sprite is None: stats[info] += 1; continue
        i = int(os.path.basename(p)[:-4]); b = io.BytesIO(); Image.fromarray(sprite, "RGBA").save(b, "PNG")
        rows.append({"seed": i, "image": b.getvalue(), "prompt": meta.get(i, {}).get("prompt", ""), "n_colors": info})
    df = pd.DataFrame(rows); os.makedirs(OUT, exist_ok=True)
    df.to_parquet(f"{OUT}/sprites_flux_{SIZE}x{SIZE}.parquet", index=False)
    n = min(len(df), 256); g = Image.new("RGBA", (16 * SIZE * 4, (n + 15) // 16 * SIZE * 4), (40, 40, 40, 255))
    for k in range(n):
        im = Image.open(io.BytesIO(df.image[k])).resize((SIZE * 4, SIZE * 4), Image.NEAREST)
        g.alpha_composite(im, ((k % 16) * SIZE * 4, (k // 16) * SIZE * 4))
    g.save(f"{OUT}/preview_{SIZE}.png")
    print(json.dumps({"kept": len(df), **stats, "mean_colors": float(df.n_colors.mean()) if len(df) else 0}))


if __name__ == "__main__":
    main()
