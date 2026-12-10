import io, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
C = dict(  # fill, edge
    blue=("#E8EEF4", "#5B6B7F"), green=("#EEF3E8", "#5E6B55"), purple=("#E6DCEE", "#9478A8"),
    tan=("#F5E9CC", "#8C7A55"), orange=("#F6CFA0", "#B8742A"), red=("#F0DADC", "#C0504D"),
    lblue=("#DCE6F2", "#6C8EBF"), white=("#FFFFFF", "#333333"), grey=("#F2F2F2", "#777777"))
INK = "#2F3640"

def box(ax, x, y, w, h, text, c="blue", fs=10, bold=False, r=0.08, lw=1.4, sub=None):
    f, e = C[c]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=f, ec=e, lw=lw))
    ty = y + h / 2 + (0.09 + 0.08 * sub.count("\n") if sub else 0)
    ax.text(x + w / 2, ty, text, ha="center", va="center", fontsize=fs, color="#111", weight="bold" if bold else "normal")
    if sub:
        ax.text(x + w / 2, y + h / 2 - 0.13 - 0.04 * sub.count("\n"), sub, ha="center", va="center", fontsize=fs - 2.5, color="#333")
    return (x, y, w, h)

def arrow(ax, p, q, ls="-", lw=1.2, color=INK, rad=0.0, head=True):
    ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>" if head else "-", lw=lw, color=color, ls=ls,
                shrinkA=0, shrinkB=0, mutation_scale=11, connectionstyle=f"arc3,rad={rad}"))

def poly(ax, pts, head=True, ls="-", color=INK, lw=1.2):
    xs, ys = zip(*pts)
    ax.plot(xs[:-1] + (xs[-2],), ys[:-1] + (ys[-2],), color=color, lw=lw, ls=ls, solid_capstyle="butt")
    arrow(ax, pts[-2], pts[-1], ls=ls, color=color, lw=lw, head=head)

def top(b): return (b[0] + b[2] / 2, b[1] + b[3])
def bot(b): return (b[0] + b[2] / 2, b[1])
def left(b): return (b[0], b[1] + b[3] / 2)
def right(b): return (b[0] + b[2], b[1] + b[3] / 2)

def sprite(ax, img, x, y, s):
    a = np.asarray(img.convert("RGBA")).astype(float) / 255
    bg = np.array([0.93, 0.93, 0.93])
    rgb = a[..., :3] * a[..., 3:] + bg * (1 - a[..., 3:])
    ax.imshow(rgb, extent=(x, x + s, y, y + s), interpolation="nearest", zorder=3)
    ax.add_patch(Rectangle((x, y), s, s, fill=False, ec="#333", lw=1.2, zorder=4))

