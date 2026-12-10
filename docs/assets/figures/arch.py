import sys
from common import *
OUT = sys.argv[1]
df = pd.read_parquet(sys.argv[2])
spr = {b: Image.open(io.BytesIO(df[df.biome == b].image.iloc[3])) for b in ["volcano", "glacier", "tropical", "mushroom", "desert"]}

# ---------------- Figure 1: architecture ----------------
fig, ax = plt.subplots(figsize=(13.5, 13.2))
ax.set_xlim(0, 13.5); ax.set_ylim(0, 13.2); ax.axis("off")

# left column (bottom -> top)
cx, cw = 0.5, 2.9
zb = box(ax, 0.25, 0.35, 1.6, 0.55, "Noise z", "purple", sub="z ~ N(0, I), 256-d")
cb = box(ax, 2.15, 0.35, 2.35, 0.55, "Condition vector c", "purple", sub="80-d, per-slot dropout")
pn = box(ax, 0.25, 1.3, 1.6, 0.5, "PixelNorm", "white")
mp = box(ax, 0.25, 2.1, 1.6, 0.75, "Mapping net", "lblue", sub="4 × FC, lr × 0.01")
cm = box(ax, 2.15, 1.3, 2.35, 0.75, "Cond MLP", "red", sub="FC 80→128, SiLU, FC 128→128")
rn = box(ax, 2.15, 2.35, 2.35, 0.5, "RMS-norm × cap", "white", fs=9)
arrow(ax, top(zb), bot(pn)); arrow(ax, top(pn), bot(mp)); arrow(ax, top(cb), bot(cm)); arrow(ax, top(cm), bot(rn))
plus = (1.05, 3.45)
ax.add_patch(plt.Circle(plus, 0.17, fc="white", ec=INK, lw=1.3, zorder=3)); ax.text(*plus, "+", ha="center", va="center", fontsize=13, zorder=4)
arrow(ax, top(mp), (1.05, 3.28)); poly(ax, [top(rn), (3.32, 3.45), (1.22, 3.45)])
wb = box(ax, 0.25, 3.95, 1.6, 0.55, "Style w", "tan", sub="128-d, one per layer")
arrow(ax, (1.05, 3.62), bot(wb))

const = box(ax, cx + 1.1, 5.0, cw, 0.55, "Learned constant", "grey", sub="4 × 4 × 256")
blocks, y = [], 5.85
for lab, ch in [("Style Block 4→8", "256 → 128 ch"), ("Style Block 8→16", "128 → 64 ch"), ("Style Block 16→32", "64 → 32 ch")]:
    blocks.append(box(ax, cx + 1.1, y, cw, 0.6, lab, "green", sub=ch)); y += 0.85
torgb = box(ax, cx + 1.1, y, cw, 0.6, "ToRGB", "blue", sub="1×1 modulated conv, tanh"); y += 0.85
snap = box(ax, cx + 1.1, y, cw, 0.6, "Palette snap + clean-up", "orange", sub="inference only, CPU"); y += 0.9
outb = box(ax, cx + 1.1, y, cw, 0.6, "32 × 32 sprite", "tan", bold=True)
chain = [const] + blocks + [torgb, snap, outb]
for a, b in zip(chain, chain[1:]): arrow(ax, top(a), bot(b))
# w broadcast rail
rail_x = 0.95
ax.plot([rail_x, rail_x], [4.5, torgb[1] + 0.3], color="#8C7A55", lw=1.2, ls=(0, (3, 2)))
for b in blocks + [torgb]:
    arrow(ax, (rail_x, b[1] + b[3] / 2), left(b), ls=(0, (3, 2)), color="#8C7A55")
ax.text(rail_x - 0.12, 6.9, "w to every layer", rotation=90, ha="right", va="center", fontsize=8.5, color="#8C7A55")
for i, b in enumerate(["volcano", "glacier", "tropical", "mushroom", "desert"]):
    sprite(ax, spr[b], 1.6 + i * 0.6, outb[1] + 0.75, 0.52)
ax.text(1.6, outb[1] + 1.42, "training sprites, 24-biome set", fontsize=8.5, color="#555")
arrow(ax, top(outb), (top(outb)[0], outb[1] + 0.72))

# condition-vector breakdown (bottom right)
ax.add_patch(FancyBboxPatch((4.9, 0.25), 8.3, 2.75, boxstyle="round,pad=0,rounding_size=0.12", fc="#FBF8FC", ec="#9478A8", lw=1.2, ls=(0, (4, 3))))
ax.text(5.1, 2.72, "Condition vector c  (what the game passes in)", fontsize=11, weight="bold", va="center")
slots = [("palette", "8 colours + mask", "32", "auto", "orange"), ("cluster", "DINOv2 k-means", "32", "auto", "lblue"),
         ("scalars", "fill, colours,\nsymmetry, brightness", "4", "auto", "green"), ("biome", "temp, humidity,\n6 tags", "8", "dataset tag", "purple")]
for i, (n, d, dim, src, c) in enumerate(slots):
    x = 5.15 + i * 1.95
    box(ax, x, 1.05, 1.75, 1.3, n, c, bold=True, fs=10.5)
    ax.text(x + 0.875, 1.42, d, ha="center", va="center", fontsize=8)
    ax.text(x + 0.875, 1.97, f"{dim}-d · {src}", ha="center", va="center", fontsize=8, color="#444")
ax.text(5.15, 0.62, "+ 4 presence flags = 80 floats, +0.99% params.  Each slot is dropped at random in training\n"
        "(palette, cluster, scalars 30%, biome 20%), so the game can pass any subset; all dropped = unconditional.", fontsize=8, va="center", color="#333")

# zoom panel: style block internals
px, py, pw, ph = 5.6, 3.55, 7.65, 8.75
ax.add_patch(Rectangle((px, py), pw, ph, fill=False, ec="#7F8C99", lw=1.3, ls=(0, (5, 3))))
b0 = blocks[1]
ax.plot([b0[0] + b0[2], px], [b0[1] + b0[3], py + ph], color="#555", lw=1, ls=(0, (2, 2)))
ax.plot([b0[0] + b0[2], px], [b0[1], py], color="#555", lw=1, ls=(0, (2, 2)))
ax.add_patch(FancyBboxPatch((px + 0.35, py + 0.35), pw - 0.7, ph - 1.05, boxstyle="round,pad=0,rounding_size=0.25", fc="#EEF3E8", ec="#5E6B55", lw=1.3))
ax.text(px + 0.35, py + ph - 0.38, "Style Block  (one per octave, ×3 at 32×32)", fontsize=12, weight="bold", va="center")
mx, mw = px + 1.0, 3.4
fl = [("Features  H × W × C_in", "white", None),
      ("Modulated conv 3×3 + demod", "lblue", "kernel scaled by A₁(w), StyleGAN2 eq. 1–3"),
      ("+ noise · B₁,  bias,  LeakyReLU", "white", None),
      ("Modulated conv 3×3 + demod", "lblue", "C_in → 4·C_out, scaled by A₂(w)"),
      ("+ noise · B₂,  bias,  LeakyReLU", "white", None),
      ("Pixel shuffle ×2", "orange", "4·C_out channels → 2 × 2 pixels, no blur"),
      ("Features  2H × 2W × C_out", "white", None)]
bs, yy = [], py + 0.75
for t, c, s in fl:
    h = 0.72 if s else 0.5
    bs.append(box(ax, mx, yy, mw, h, t, c, sub=s, fs=10)); yy += h + 0.42
for a, b in zip(bs, bs[1:]): arrow(ax, top(a), bot(b))
wx = mx + mw + 0.75
wtop = box(ax, wx + 0.6, bs[-1][1] + 0.05, 1.35, 0.5, "w", "tan", bold=True)
for k, i in enumerate([1, 3]):
    a = box(ax, wx, bs[i][1] + 0.11, 1.1, 0.5, f"Affine A{'₁₂'[k]}", "tan", fs=9.5)
    arrow(ax, left(a), right(bs[i]))
    poly(ax, [bot(wtop), (wtop[0] + wtop[2] / 2, a[1] + a[3] / 2), right(a)] if False else [(wx + 1.27, wtop[1]), (wx + 1.27, a[1] + a[3] / 2), right(a)])
for k, i in enumerate([2, 4]):
    nb = box(ax, wx, bs[i][1], 1.1, 0.5, f"noise ε", "white", fs=9.5)
    arrow(ax, left(nb), right(bs[i]), ls=(0, (3, 2)))
ax.text(px + pw - 0.45, py + 0.55, "per-pixel noise only in training", ha="right", fontsize=8.5, color="#555")

fig.savefig(OUT + "/architecture.png", dpi=170, bbox_inches="tight", facecolor="white")
fig.savefig(OUT + "/architecture.svg", bbox_inches="tight", facecolor="white")
