"""Before/after grid for prep.py: each cell is the old sprite and the prepped one, same seed, x4.
Rejected seeds show the old sprite and a red cell labelled with the reason's initials.

  python prep_grid.py OLD.parquet PREPPED.parquet OUT.png [--n 64] [--seed 0] [--rejects-only]
"""
import argparse, io, json
import numpy as np, pandas as pd
from PIL import Image, ImageDraw

S, BG = 4, (40, 40, 40, 255)


def tile(png_bytes):
    im = Image.open(io.BytesIO(png_bytes)).convert("RGBA").resize((32 * S, 32 * S), Image.NEAREST)
    t = Image.new("RGBA", im.size, BG)
    t.alpha_composite(im)
    return t


def guides(t):
    d = ImageDraw.Draw(t)
    y = 31 * S                           # top of row 31: prepped content should sit right above it
    d.line([(0, y), (32 * S, y)], fill=(90, 90, 160, 255))
    d.line([(16 * S, 0), (16 * S, 32 * S)], fill=(90, 90, 160, 255))
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("old"); ap.add_argument("new"); ap.add_argument("out")
    ap.add_argument("--n", type=int, default=64); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rejects-only", action="store_true")
    a = ap.parse_args()
    old = pd.read_parquet(a.old).set_index("seed")
    new = pd.read_parquet(a.new).set_index("seed")
    rej = {}
    base = a.new[:-8] if a.new.endswith(".parquet") else a.new
    for l in open(base + ".rejects.jsonl"):
        r = json.loads(l); rej[r["seed"]] = r["reason"]
    seeds = [s for s in old.index if s in rej] if a.rejects_only else list(old.index)
    rng = np.random.default_rng(a.seed)
    seeds = sorted(rng.choice(seeds, min(a.n, len(seeds)), replace=False).tolist())
    cols = 8
    cw, ch = 32 * S * 2 + 6, 32 * S + 14
    g = Image.new("RGBA", (cols * cw, (len(seeds) + cols - 1) // cols * ch), (20, 20, 20, 255))
    d = ImageDraw.Draw(g)
    for k, s in enumerate(seeds):
        x, y = (k % cols) * cw, (k // cols) * ch
        g.alpha_composite(guides(tile(old.loc[s, "image"])), (x, y))
        if s in new.index:
            g.alpha_composite(guides(tile(new.loc[s, "image"])), (x + 32 * S + 2, y))
            label = f"{s}"
        else:
            g.paste((120, 20, 20, 255), (x + 32 * S + 2, y, x + 64 * S + 2, y + 32 * S))
            label = f"{s} {rej.get(s, '?')}"
        d.text((x + 2, y + 32 * S + 1), label, fill=(200, 200, 200, 255))
    g.save(a.out)
    print(a.out, len(seeds))


if __name__ == "__main__":
    main()
