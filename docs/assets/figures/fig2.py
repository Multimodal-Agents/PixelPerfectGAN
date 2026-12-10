import sys
from common import *
from matplotlib.patches import Circle
OUT = sys.argv[1]
df = pd.read_parquet(sys.argv[2])
row = lambda b, k=3: Image.open(io.BytesIO(df[df.biome == b].image.iloc[k]))
gen = Image.open(sys.argv[3])  # proof grid; crop generated tiles from it
def tile(r, c):  # biomes_examples.png: header 24px, rows 100px, cond column tiles start at x=862
    x0, y0 = 862 + 100 * c, 24 + 100 * r + 2
    return gen.crop((x0, y0, x0 + 96, y0 + 96)).resize((32, 32), Image.NEAREST)

fig, ax = plt.subplots(figsize=(17, 6.4))
ax.set_xlim(0, 17); ax.set_ylim(0, 6.4); ax.axis("off")
for x in (5.55, 11.35): ax.plot([x, x], [0.4, 6.2], color="#AAA", lw=1, ls=(0, (2, 3)))
M = dict(fontsize=17, ha="center", va="center", family="serif")

# (a) adversarial setup with projection D
z = box(ax, 0.2, 3.9, 0.9, 0.75, "$z$", "white", fs=17); c = box(ax, 0.2, 2.6, 0.9, 0.75, "$c$", "white", fs=17)
G = box(ax, 1.75, 3.1, 0.95, 1.0, "$G$", "green", fs=20)
arrow(ax, right(z), (1.75, 3.85), rad=-0.15); arrow(ax, right(c), (1.75, 3.35), rad=0.15)
sprite(ax, tile(0, 0), 3.25, 3.15, 0.9); ax.text(3.7, 2.92, r"$\hat{x}=G(z,c)$", fontsize=12, ha="center", va="top", family="serif")
arrow(ax, right(G), (3.25, 3.6))
sprite(ax, row("desert", 0), 3.25, 0.9, 0.9); ax.text(3.7, 0.67, "$x$ (real row)", fontsize=12, ha="center", va="top", family="serif")
D = box(ax, 4.45, 2.15, 0.95, 1.0, "$D$", "blue", fs=20)
arrow(ax, (4.15, 3.55), (4.62, 3.15), rad=0.2); arrow(ax, (4.15, 1.35), (4.62, 2.15), rad=-0.2)
poly(ax, [bot(c), (0.65, 1.95), (4.92, 1.95), (4.92, 2.15)], ls=(0, (3, 2)), color="#9478A8")
ax.text(2.0, 2.02, "same $c$ (projection)", fontsize=9.5, color="#9478A8", ha="center", va="bottom")
ax.annotate("", xy=(4.92, 4.05), xytext=(4.92, 3.15), arrowprops=dict(arrowstyle="-|>", ls=(0, (2, 2)), color=INK, lw=1.2))
ax.text(5.4, 4.15, r"$\psi(\phi(x)) + \langle \phi(x), Ec \rangle$", fontsize=11, ha="right", va="bottom", family="serif")
ax.text(2.8, 5.55, "non-saturating loss · R1 (γ=1)\nDiffAugment + ADA (p=0.3) · mode-seeking", fontsize=9, ha="center", va="center", color="#444")
ax.text(2.8, 0.15, "(a)", **{**M, "fontsize": 16})

# (b) palette swap + adherence loss
ci = box(ax, 5.85, 4.35, 1.45, 0.75, r"$c_i$", "white", fs=16)
pj = box(ax, 5.85, 3.25, 1.45, 0.75, r"$p_j$", "orange", fs=16)
ax.text(6.57, 5.2, "row $i$: biome, cluster, ...", fontsize=9, ha="center", va="bottom", color="#444")
ax.text(6.57, 3.15, "palette from row $j$", fontsize=9, ha="center", va="top", color="#444")
G2 = box(ax, 7.85, 3.7, 0.95, 1.0, "$G$", "green", fs=20)
arrow(ax, right(ci), (7.85, 4.45), rad=-0.1); arrow(ax, right(pj), (7.85, 3.95), rad=0.1)
sprite(ax, tile(1, 1), 9.35, 3.75, 0.9); arrow(ax, right(G2), (9.35, 4.2))
D2 = box(ax, 10.4, 4.85, 0.75, 0.75, "$D_c$", "blue", fs=15)
ax.annotate("", xy=(10.4, 5.15), xytext=(10.25, 4.65), arrowprops=dict(arrowstyle="-|>", ls=(0, (2, 2)), color=INK, lw=1.2))
ax.text(10.78, 5.7, "palette slot hidden", fontsize=8.5, ha="center", va="bottom", color="#444")
# colour-space panel
sq = (7.6, 0.85, 3.4, 2.2)
ax.add_patch(Rectangle(sq[:2], sq[2], sq[3], fill=False, ec="#333", lw=1.4))
ax.text(sq[0] + 0.12, sq[1] + sq[3] - 0.12, "RGB", fontsize=12, va="top", family="serif", style="italic")
pal = [(8.3, 2.45, "#3a2a24"), (9.2, 1.4, "#6fe0f0"), (10.35, 2.35, "#e8f8ff")]
px = [(8.0, 1.95), (8.75, 2.7), (9.55, 1.75), (9.0, 1.1), (10.05, 2.0), (10.6, 2.65)]
for x, y, col in pal: ax.add_patch(Circle((x, y), 0.11, fc=col, ec="#222", lw=1.2, zorder=4))
for x, y in px:
    near = min(pal, key=lambda p: (p[0] - x) ** 2 + (p[1] - y) ** 2)
    ax.add_patch(Circle((x, y), 0.065, fc="#C0504D", ec="#222", lw=0.8, zorder=4))
    arrow(ax, (x, y), (near[0] + (x - near[0]) * 0.3, near[1] + (y - near[1]) * 0.3), lw=0.9, color="#C0504D")
ax.text(sq[0], sq[1] - 0.1, r"red: pixels of $\hat{x}$   circles: colours of $p_j$", fontsize=8.5, ha="left", va="top", color="#444")
ax.plot([7.1, 7.6], [1.45, 1.75], color=INK, lw=1.5, ls=(0, (1, 1.5)))
ax.text(7.05, 1.35, "palette-\nadherence\nloss", fontsize=11, ha="right", va="center", family="serif")
ax.text(8.45, 0.15, "(b)", **{**M, "fontsize": 16})

# (c) where c comes from
xs = 11.7
r0 = sprite(ax, row("glacier", 7), xs, 4.35, 0.85)
ax.text(xs + 0.42, 5.3, "FLUX.2-klein render", fontsize=9, ha="center", va="bottom", color="#444")
st = [("compress", "flood bg, quantize,\n32×32 vote", "orange"), ("prep", "align, outline, ramps,\nCLIP filter", "green")]
x = xs + 1.15
for t, s, col in st:
    b = box(ax, x, 4.25, 1.75, 1.1, t, col, bold=True, fs=11.5, sub=s)
    arrow(ax, (x - 0.3, 4.77), (x, 4.77)); x += 2.05
outs = [("palette", "orange", 13.0), ("scalars", "green", 14.3), ("cluster", "lblue", 15.6)]
for t, col, ox in outs:
    b = box(ax, ox, 2.65, 1.15, 0.6, t, col, fs=10.5)
    arrow(ax, (x - 1.17, 4.25), top(b), rad=0.0 if ox > 15 else 0.08)
ax.text(16.18, 2.5, "DINOv2 + k-means", fontsize=8, ha="center", va="top", color="#444")
bio = box(ax, 11.75, 2.65, 1.0, 0.6, "biome", "purple", fs=10.5)
ax.text(12.25, 2.5, "dataset tag", fontsize=8, ha="center", va="top", color="#444")
cc = box(ax, 13.6, 0.95, 1.6, 0.8, "$c$", "white", fs=18)
for b in [bio] + [(ox, 2.65, 1.15, 0.6) for _, _, ox in outs]:
    arrow(ax, bot(b), (top(cc)[0] + (bot(b)[0] - top(cc)[0]) * 0.25, top(cc)[1]))
ax.text(14.4, 0.15, "(c)", **{**M, "fontsize": 16})

fig.savefig(OUT + "/training.png", dpi=170, bbox_inches="tight", facecolor="white")
fig.savefig(OUT + "/training.svg", bbox_inches="tight", facecolor="white")
