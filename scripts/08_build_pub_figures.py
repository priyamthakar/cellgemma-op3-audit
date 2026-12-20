"""Rebuild main figures 1-4 at Nature Machine Intelligence double-column width.

Reads <repo>/paper/tables/*.csv for plotting, then reads the plotted coordinates back
from the Matplotlib artists and compares them with paper_summary.json. Writes to
<repo>/paper/figures_pub/ by default. Run: python scripts/08_build_pub_figures.py
"""
from __future__ import annotations

import io
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.transforms import blended_transform_factory
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
PAPER = ROOT / "paper"
OUT = PAPER / "figures_pub"
OUT.mkdir(parents=True, exist_ok=True)
DPI = 600
W_PX = 4252                       # 180 mm at 600 DPI
W_MM = W_PX / DPI * 25.4
TOL = 1e-12

# Okabe-Ito
BLACK, ORANGE, SKY, GREEN = "#000000", "#E69F00", "#56B4E9", "#009E73"
BLUE, VERM, PURPLE = "#0072B2", "#D55E00", "#CC79A7"
INK, GREY, LIGHT = "#1A1A1A", "#8C8C8C", "#D9D9D9"

FS, FS_SMALL, FS_PANEL = 7.0, 6.5, 9.0
P = "delta_natlog_pearson"
RMSE = "delta_natlog_rmse"
R = r"$\mathit{r}$"

FROZEN = ["strict_zs_tahoe", "calibrated_fold_local_tahoe", "calibrated_fold_local_sciplex",
          "calibrated_fold_local_parse", "calibrated_fold_local_op3_local"]
FACTORIAL = ["eval_4bit_off_tahoe", "eval_4bit_off_op3_local",
             "eval_4bit_qlora_tahoe", "eval_4bit_qlora_op3_local"]
ARMS = FROZEN + FACTORIAL
NAMES = {
    "strict_zs_tahoe": "Strict ZS Tahoe",
    "calibrated_fold_local_tahoe": "Cal. Tahoe",
    "calibrated_fold_local_sciplex": "Cal. SciPlex",
    "calibrated_fold_local_parse": "Cal. Parse",
    "calibrated_fold_local_op3_local": "Cal. OP3-Local",
    "eval_4bit_off_tahoe": "4-bit Off + Tahoe",
    "eval_4bit_off_op3_local": "4-bit Off + OP3-Local",
    "eval_4bit_qlora_tahoe": "4-bit QLoRA + Tahoe",
    "eval_4bit_qlora_op3_local": "4-bit QLoRA + OP3-Local",
}

plt.rcParams.update({
    "font.family": "Arial", "font.size": FS, "text.color": INK,
    "axes.labelsize": FS, "axes.titlesize": FS, "xtick.labelsize": FS_SMALL,
    "ytick.labelsize": FS, "legend.fontsize": FS_SMALL,
    "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "cellgemma-op3-pub",
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
})

# ---------------------------------------------------------------- data

SUMMARY = json.loads((PAPER / "paper_summary.json").read_text(encoding="utf-8"))
T1, T2, T3, T4, T5 = (pd.read_csv(PAPER / "tables" / f"{n}.csv") for n in (
    "table1_frozen_3donor_unseen", "table2_causal_gate_and_uniform",
    "table3_qlora_local_decoder_factorial", "table4_tahoex1_and_cap_sensitivity",
    "table5_per_drug_28_unseen"))
S1, S2, S3, S4, S5 = (pd.DataFrame(v) for v in SUMMARY["tables"].values())


def one(df, **where):
    m = np.ones(len(df), bool)
    for k, v in where.items():
        m &= (df[k].isna() if v is None else df[k] == v).to_numpy()
    assert m.sum() == 1, f"expected one row for {where}, got {m.sum()}"
    return df.loc[m].iloc[0]


def triple(row):
    return tuple(float(row[c]) for c in ("estimate", "ci95_lo", "ci95_hi"))


CHECKS = {"n": 0}


def same(drawn, truth, what):
    drawn, truth = np.asarray(drawn, float), np.asarray(truth, float)
    assert drawn.shape == truth.shape and np.allclose(drawn, truth, rtol=0, atol=TOL), \
        f"numeric mismatch {what}: drawn={drawn} truth={truth}"
    CHECKS["n"] += drawn.size


# ---------------------------------------------------------------- drawing helpers

def new_fig(height_mm):
    h_px = round(height_mm / 25.4 * DPI)
    fig = plt.figure(figsize=(W_PX / DPI, h_px / DPI), dpi=DPI)
    fig._h_mm = h_px / DPI * 25.4
    return fig


def axes_mm(fig, left, top, width, height):
    H = fig._h_mm
    return fig.add_axes([left / W_MM, 1 - (top + height) / H, width / W_MM, height / H])


def text_mm(fig, x, y, s, **kw):
    """Text positioned in millimetres from the top-left corner."""
    kw.setdefault("va", "center")
    kw.setdefault("ha", "left")
    return fig.text(x / W_MM, 1 - y / fig._h_mm, s, **kw)


def panel_letter(fig, letter, y_mm, x_mm=1.0):
    text_mm(fig, x_mm, y_mm, letter, fontsize=FS_PANEL, fontweight="bold", color=BLACK)


def interval(ax, y, est, lo, hi, color, marker="o", ms=3.8):
    """Draw CI + point; return a reader that recovers (est, lo, hi) from the artists."""
    lc = ax.hlines(y, lo, hi, color=color, linewidth=1.2, zorder=3)
    for x in (lo, hi):
        ax.plot([x, x], [y - 0.18, y + 0.18], color=color, lw=0.9, solid_capstyle="butt", zorder=3)
    pt, = ax.plot([est], [y], marker=marker, ms=ms, mec=color, mfc=color, mew=0.7, ls="none", zorder=4)

    def read():
        seg = lc.get_segments()[0]
        return (pt.get_xdata()[0], seg[0][0], seg[1][0])

    x0, x1 = ax.get_xlim()
    assert x0 < lo and hi < x1, f"interval ({lo}, {hi}) clipped by xlim ({x0}, {x1})"
    return read


def zero_line(ax):
    ax.axvline(0, color=GREY, lw=0.7, zorder=1)


def xgrid(ax):
    ax.grid(axis="x", color="#EBEBEB", lw=0.5)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------- QA + export

def all_texts(fig):
    return [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]


def qa_layout(fig, name):
    """Every text >= 6 pt, inside the canvas, and not overlapping another text."""
    fig.canvas.draw()
    ren = fig.canvas.get_renderer()
    W, H = fig.canvas.get_width_height()
    # findobj also returns tick labels that sit outside the view limits (never painted)
    skip = set()
    for ax in fig.axes:
        for axis, lim in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
            lo, hi = sorted(lim)
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if not (lo - 1e-9 <= tick.get_loc() <= hi + 1e-9):
                    skip.update((tick.label1, tick.label2))
    texts = [t for t in all_texts(fig) if t not in skip]
    small = [(t.get_text(), t.get_fontsize()) for t in texts if t.get_fontsize() < 6.0]
    assert not small, f"{name}: text below 6 pt {small}"
    boxes = []
    for t in texts:
        bb = t.get_window_extent(ren)
        assert bb.x0 >= 0 and bb.y0 >= 0 and bb.x1 <= W and bb.y1 <= H, \
            f"{name}: text clipped: {t.get_text()!r} {bb.bounds}"
        boxes.append((t, bb))
    hits = []
    for i, (a, ba) in enumerate(boxes):
        for b, bb in boxes[i + 1:]:
            ra, rb = a.get_rotation() % 90, b.get_rotation() % 90
            if ra and rb:
                continue  # parallel slanted labels are checked by spacing in fig3
            dx = min(ba.x1, bb.x1) - max(ba.x0, bb.x0)
            dy = min(ba.y1, bb.y1) - max(ba.y0, bb.y0)
            if dx > 1 and dy > 1:
                hits.append((a.get_text(), b.get_text()))
    assert not hits, f"{name}: overlapping text {hits}"
    for leg in fig.findobj(matplotlib.legend.Legend):
        lb = leg.get_window_extent(ren)
        assert lb.x0 >= 0 and lb.y0 >= 0 and lb.x1 <= W and lb.y1 <= H, f"{name}: legend clipped"
        for ax in fig.axes:
            ab = ax.get_window_extent(ren)
            dx = min(lb.x1, ab.x1) - max(lb.x0, ab.x0)
            dy = min(lb.y1, ab.y1) - max(lb.y0, ab.y0)
            if dx > 1 and dy > 1:
                # allowed only if the legend area holds no data
                for line in ax.lines:
                    xy = line.get_xydata()
                    if len(xy) == 1:
                        px = line.get_transform().transform(xy)[0]
                        assert not lb.contains(*px), f"{name}: legend covers a data point"


def export(fig, name):
    qa_layout(fig, name)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI)
    buf.seek(0)
    im = Image.open(buf).convert("RGBA")
    white = Image.new("RGBA", im.size, (255, 255, 255, 255))
    Image.alpha_composite(white, im).convert("RGB").save(OUT / f"{name}.png", dpi=(DPI, DPI))
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(OUT / f"{name}.svg", metadata={"Date": None})
    plt.close(fig)


# ---------------------------------------------------------------- figure 1

def fig1():
    comps = [
        ("Matched - Reassigned", "Length-conditioned reassignment", BLUE, "o"),
        ("Matched - Reassigned_uniform", "Uniform reassignment", SKY, "s"),
        ("Matched - MeanShift", "Arm-specific mean shift (Strict ZS only)", GREEN, "^"),
        ("Matched - FoldLocal_MeanShift", "Fold-local mean shift (= arm-specific in Cal. arms)", ORANGE, "D"),
        ("Matched - GroupedCV_Ridge", "GroupedCV Ridge", PURPLE, "v"),
    ]
    # Calibrated arms: arm-specific MeanShift is dropped only if identical to FoldLocal.
    for m in FROZEN[1:]:
        for metric in (P, RMSE):
            a = triple(one(S2, group="frozen", method=m, metric=metric, contrast="Matched - MeanShift"))
            b = triple(one(S2, group="frozen", method=m, metric=metric, contrast="Matched - FoldLocal_MeanShift"))
            assert np.allclose(a, b, rtol=0, atol=TOL), f"{m}: MeanShift differs from FoldLocal"

    left, width = 34.0, 141.0
    fig = new_fig(142)
    text_mm(fig, left, 3.0, "Frozen unseen audit", fontweight="bold")
    text_mm(fig, left + width, 3.0, "All rows: $\\mathit{n}$ = 3 donors, $\\mathit{K}$ = 28 unseen drugs",
            ha="right", fontsize=FS_SMALL)
    panel_letter(fig, "a", 3.0)
    ax = axes_mm(fig, left, 6.0, width, 22.0)
    ax.set_xlim(-0.025, 0.245)
    ax.set_ylim(len(FROZEN) - 0.5, -0.5)
    zero_line(ax)
    xgrid(ax)
    for y, m in enumerate(FROZEN):
        read = interval(ax, y, *triple(one(T1, method=m, metric=P)), color=INK)
        same(read(), triple(one(S1, method=m, metric=P)), f"fig1a {m}")
    ax.set_yticks(range(len(FROZEN)), [NAMES[m] for m in FROZEN])
    ax.set_xlabel(f"Delta natural-log Pearson {R} (95% drug-clustered CI)", labelpad=2)

    panel_letter(fig, "b", 39.5)
    text_mm(fig, left, 39.5, "Frozen causal controls: matched minus comparator", fontweight="bold")
    handles = [Line2D([], [], color=c, marker=mk, ms=3.8, lw=1.2, label=lab) for _, lab, c, mk in comps]
    fig.legend(handles=handles, loc="upper left", ncol=3, frameon=False,
               bbox_to_anchor=(left / W_MM, 1 - 41.5 / fig._h_mm), borderaxespad=0,
               handlelength=1.8, columnspacing=1.6, handletextpad=0.5, borderpad=0, labelspacing=0.35)

    rows, groups, dividers, y = [], [], [], 0.0
    for gi, m in enumerate(FROZEN):
        if gi:
            dividers.append(y - 0.5 + 0.3)
            y += 0.6
        start = y
        for comp in comps:
            if comp[0] == "Matched - MeanShift" and m != "strict_zs_tahoe":
                continue
            rows.append((y, m, comp))
            y += 1
        groups.append(((start + y - 1) / 2, NAMES[m]))
    ax = axes_mm(fig, left, 50.5, width, 82.0)
    ax.set_xlim(-0.35, 0.05)
    ax.set_ylim(y - 0.4, -0.6)
    zero_line(ax)
    xgrid(ax)
    trans = blended_transform_factory(fig.transFigure, ax.transData)
    for yd in dividers:
        ax.add_line(Line2D([3 / W_MM, (left + width) / W_MM], [yd, yd], transform=trans,
                           color="#BFBFBF", lw=0.6, clip_on=False))
    for ypos, m, (contrast, _, color, marker) in rows:
        key = dict(group="frozen", method=m, metric=P, contrast=contrast)
        read = interval(ax, ypos, *triple(one(T2, **key)), color=color, marker=marker)
        same(read(), triple(one(S2, **key)), f"fig1b {m} {contrast}")
    ax.set_yticks([g[0] for g in groups], [g[1] for g in groups])
    ax.tick_params(axis="y", length=0, pad=4)
    ax.set_xlabel(f"Matched minus comparator, delta natural-log Pearson {R} (95% drug-clustered CI)", labelpad=2)
    assert len(rows) == 21
    export(fig, "fig1_frozen_audit_and_causal_gate")


# ---------------------------------------------------------------- figure 2

def fig2():
    contrasts = [
        ("QLoRA_Stage1_Effect", "QLoRA Stage-1 effect (Tahoe decoder)"),
        ("QLoRA_Stage1_Effect_OP3Local", "QLoRA Stage-1 effect (OP3-Local decoder)"),
        ("LocalDecoder_Stage2_Effect", "OP3-Local decoder effect (4-bit Off)"),
        ("LocalDecoder_Stage2_Effect_QLoRAOn", "OP3-Local decoder effect (4-bit QLoRA)"),
        ("Joint_Adaptation_Effect", "Joint: QLoRA + OP3-Local vs Off + Tahoe"),
        ("Interaction", "Interaction (QLoRA × decoder)"),
    ]
    left, width = 58.0, 118.0
    fig = new_fig(84)
    panel_letter(fig, "a", 3.0)
    text_mm(fig, left, 3.0, "Factorial cells", fontweight="bold")
    text_mm(fig, left + width, 3.0, "All rows: $\\mathit{n}$ = 3 donors, $\\mathit{K}$ = 28 unseen drugs",
            ha="right", fontsize=FS_SMALL)
    ax = axes_mm(fig, left, 5.5, width, 17.0)
    ax.set_xlim(-0.005, 0.23)
    ax.set_ylim(len(FACTORIAL) - 0.5, -0.5)
    zero_line(ax)
    xgrid(ax)
    for y, m in enumerate(FACTORIAL):
        color = VERM if m.endswith("op3_local") else BLUE
        marker = "s" if "qlora" in m else "o"
        read = interval(ax, y, *triple(one(T3, method=m, metric=P)), color=color, marker=marker)
        same(read(), triple(one(S3, method=m, metric=P)), f"fig2a {m}")
    ax.set_yticks(range(len(FACTORIAL)), [NAMES[m] for m in FACTORIAL])
    ax.set_xlabel(f"Delta natural-log Pearson {R} (95% drug-clustered CI)", labelpad=2)

    panel_letter(fig, "b", 37.0)
    text_mm(fig, left, 37.0, "Paired factorial effects", fontweight="bold")
    ys = [0, 1, 2, 3, 4.5, 5.5]
    ax = axes_mm(fig, left, 39.5, width, 34.0)
    ax.set_xlim(-0.06, 0.145)
    ax.set_ylim(6.0, -0.5)
    zero_line(ax)
    xgrid(ax)
    trans = blended_transform_factory(fig.transFigure, ax.transData)
    ax.add_line(Line2D([3 / W_MM, (left + width) / W_MM], [3.75, 3.75], transform=trans,
                       color="#BFBFBF", lw=0.6, clip_on=False))
    for y, (c, _) in zip(ys, contrasts):
        key = dict(method="2x2 factorial", metric=P, contrast=c)
        read = interval(ax, y, *triple(one(T3, **key)), color=INK)
        same(read(), triple(one(S3, **key)), f"fig2b {c}")
    ax.set_yticks(ys, [lab for _, lab in contrasts])
    ax.set_xlabel(f"Difference in delta natural-log Pearson {R} (95% drug-clustered CI)", labelpad=2)
    export(fig, "fig2_2x2_qlora_local_decoder_factorial")


# ---------------------------------------------------------------- figure 3

def fig3():
    fl_col = f"Matched - FoldLocal_MeanShift::{P}"

    def matrices(df):
        val = df.pivot(index="method", columns="drug", values=P).loc[ARMS]
        diff = df.pivot(index="method", columns="drug", values=fl_col).loc[ARMS]
        return val, diff

    val, diff = matrices(T5)
    order = val.mean(axis=0).sort_values(ascending=False).index.tolist()
    val, diff = val[order], diff[order]
    n = len(order)
    assert n == 28 and val.notna().all().all() and diff.notna().all().all()
    base_all = val - diff
    assert (base_all.max(axis=0) - base_all.min(axis=0)).max() < TOL, "baseline differs between arms"
    base = base_all.iloc[0]
    above = {m: int((diff.loc[m] > 0).sum()) for m in ARMS}
    worst5 = diff.mean(axis=0).sort_values().index[:5].tolist()
    # Claims the manuscript / brief rely on.
    assert above["eval_4bit_qlora_op3_local"] == 6 and above["calibrated_fold_local_op3_local"] == 5, above
    assert set(worst5) == {"Vorinostat", "Midostaurin", "Scriptaid", "PD-0325901", "MGCD-265"}, worst5

    left, width = 34.0, 134.0
    fig = new_fig(150)
    col_mm = width / n
    panel_letter(fig, "a", 3.0)
    text_mm(fig, left, 3.0, "Per-drug correlation against the fold-local mean shift baseline", fontweight="bold")

    hi = [("eval_4bit_qlora_op3_local", PURPLE, "o", +0.17), ("calibrated_fold_local_op3_local", GREEN, "D", -0.17)]
    others = [m for m in ARMS if m not in {h[0] for h in hi}]
    handles = [Line2D([], [], color=BLACK, lw=1.8, label="FoldLocal mean shift (baseline)")]
    for m, color, marker, _ in hi:
        handles.append(Line2D([], [], color=color, marker=marker, ms=4, ls="none",
                              label=f"{NAMES[m]} ({above[m]}/{n} above baseline)"))
    handles.append(Line2D([], [], color="#A6A6A6", marker="o", ms=2.6, ls="none", label="Other seven arms"))
    handles.append(Line2D([], [], color=INK, marker="o", ms=4, ls="none", label="Highlighted, filled: above"))
    handles.append(Line2D([], [], color=INK, marker="o", mfc="white", ms=4, ls="none", label="Highlighted, open: at or below"))
    fig.legend(handles=handles, loc="upper left", ncol=3, frameon=False,
               bbox_to_anchor=(left / W_MM, 1 - 5.5 / fig._h_mm), borderaxespad=0, borderpad=0,
               handlelength=1.4, columnspacing=1.6, handletextpad=0.5, labelspacing=0.35)

    ax = axes_mm(fig, left, 13.5, width, 52.0)
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(-0.20, 0.52)
    ax.axhline(0, color=GREY, lw=0.9, zorder=1)
    for i in range(1, n):
        ax.axvline(i - 0.5, color="#EBEBEB", lw=0.5, zorder=0)
    for i, d in enumerate(order):
        line, = ax.plot([i - 0.38, i + 0.38], [base[d], base[d]], color=BLACK, lw=1.8,
                        solid_capstyle="butt", zorder=4)
        src = one(S5, method="eval_4bit_qlora_op3_local", drug=d)
        same(line.get_ydata()[0], src[P] - src[fl_col], f"fig3a baseline {d}")
        for m in others:
            p, = ax.plot([i], [val.loc[m, d]], marker="o", ms=2.6, mfc="#A6A6A6", mec="none", ls="none", zorder=2)
            same(p.get_ydata()[0], one(S5, method=m, drug=d)[P], f"fig3a {m} {d}")
        for m, color, marker, off in hi:
            p, = ax.plot([i + off], [val.loc[m, d]], marker=marker, ms=3.4, mec=color,
                         mfc=color if diff.loc[m, d] > 0 else "white", mew=0.8, ls="none", zorder=5)
            same(p.get_ydata()[0], one(S5, method=m, drug=d)[P], f"fig3a {m} {d}")
    assert min(val.min().min(), base.min()) > -0.20 and max(val.max().max(), base.max()) < 0.52
    ax.set_xticks([])
    ax.set_ylabel(f"Delta natural-log Pearson {R}", labelpad=2)

    panel_letter(fig, "b", 71.0)
    text_mm(fig, left, 71.0, "All nine arms minus baseline (dot: above baseline)", fontweight="bold")
    ax = axes_mm(fig, left, 74.0, width, 39.6)
    cmap = LinearSegmentedColormap.from_list("vm_bl", [VERM, "#FFFFFF", BLUE])
    lim = 0.5
    assert diff.abs().max().max() <= lim
    im = ax.pcolormesh(np.arange(n + 1) - 0.5, np.arange(len(ARMS) + 1) - 0.5, diff.to_numpy(),
                       cmap=cmap, norm=Normalize(-lim, lim), shading="flat", linewidth=0)
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(len(ARMS) - 0.5, -0.5)
    truth = np.array([[one(S5, method=m, drug=d)[fl_col] for d in order] for m in ARMS])
    same(np.asarray(im.get_array()).reshape(truth.shape), truth, "fig3b heatmap")
    for k in range(1, n):
        ax.axvline(k - 0.5, color="white", lw=0.6)
    for k in range(1, len(ARMS)):
        ax.axhline(k - 0.5, color="white", lw=0.6)
    ax.axhline(len(FROZEN) - 0.5, color=BLACK, lw=0.9)
    iy, ix = np.nonzero(diff.to_numpy() > 0)
    ax.plot(ix, iy, "o", ms=2.6, color=BLACK, ls="none")
    assert len(ix) == sum(above.values())
    ax.set_yticks(range(len(ARMS)), [NAMES[m] for m in ARMS])
    ax.tick_params(axis="y", length=0, pad=3)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(range(n), order, rotation=60, ha="right", rotation_mode="anchor")
    ax.tick_params(axis="x", labelsize=FS_SMALL, length=2, pad=1)
    for lab in ax.get_xticklabels():
        if lab.get_text() in worst5:
            lab.set_fontweight("bold")
    # slanted labels: perpendicular distance between neighbours must exceed the font height
    assert col_mm * math.sin(math.radians(60)) > FS_SMALL * 25.4 / 72 * 1.15
    trans = blended_transform_factory(ax.transAxes, ax.transData)
    ax.text(1.008, -0.95, "Above", transform=trans, fontsize=FS_SMALL, fontweight="bold", va="center")
    for k, m in enumerate(ARMS):
        ax.text(1.008, k, f"{above[m]}/{n}", transform=trans, fontsize=FS_SMALL, va="center")

    cax = axes_mm(fig, left + 54, 139.0, 54.0, 2.4)
    edges = np.linspace(-lim, lim, 257)  # drawn as vector cells, not Matplotlib's colorbar image
    cax.pcolormesh(edges, [0, 1], (edges[:-1] + edges[1:])[None, :] / 2, cmap=cmap,
                   norm=Normalize(-lim, lim), shading="flat", edgecolors="face", linewidth=0.3)
    cax.set_yticks([])
    cax.set_xticks([-0.5, -0.25, 0, 0.25, 0.5])
    for s in cax.spines.values():
        s.set_visible(True)
        s.set_linewidth(0.5)
    cax.tick_params(length=2, pad=1, labelsize=FS_SMALL)
    cax.set_xlabel(f"Arm minus baseline, delta natural-log Pearson {R}", labelpad=1.5, fontsize=FS_SMALL)
    text_mm(fig, 2.0, 147.0, "Bold drug names: five largest mean deficits across the nine arms",
            fontsize=FS_SMALL)
    export(fig, "fig3_per_drug_heterogeneity")
    return order, above, worst5


# ---------------------------------------------------------------- figure 4

def fig4():
    blocks = [
        ("Unseen drugs ($\\mathit{n}$ = 3, $\\mathit{K}$ = 28)",
         [("Tahoe-x1 embedding Ridge", "Tahoe-x1 unseen tx1", BLUE),
          ("Log1p control expression Ridge", "Tahoe-x1 unseen expr_raw", ORANGE)]),
        ("Seen drugs ($\\mathit{n}$ = 3, $\\mathit{K}$ = 110)",
         [("Tahoe-x1 embedding Ridge", "Tahoe-x1 seen tx1", BLUE),
          ("Log1p control expression Ridge", "Tahoe-x1 seen expr_raw", ORANGE)]),
        ("Cap pilot, Strict ZS Tahoe ($\\mathit{n}$ = 1, $\\mathit{K}$ = 5)",
         [(f"{c:,} tokens", f"Cap strict_zs_tahoe {c}", GREEN) for c in (2048, 4096, 8192)]),
        ("Cap pilot, Cal. Tahoe ($\\mathit{n}$ = 1, $\\mathit{K}$ = 5)",
         [(f"{c:,} tokens", f"Cap calibrated_fold_local_tahoe {c}", PURPLE) for c in (2048, 4096, 8192)]),
    ]
    headers, rows, y = [], [], 0.0
    for title, arms in blocks:
        headers.append((y, title))
        y += 1
        for label, method, color in arms:
            rows.append((y, label, method, color))
            y += 1
        y += 0.3
    last_shared = rows[-1][0]
    assert len(rows) == 10

    row_mm, top = 5.0, 9.0
    a_left, a_w, b_left, b_w = 52.0, 58.0, 117.0, 59.0
    a_end = last_shared + 0.7
    y_div, y_oh = last_shared + 0.85, last_shared + 1.6
    oracle_y = [y_oh + 1 + i for i in range(3)]
    b_end = oracle_y[-1] + 0.6
    y0 = -0.5
    fig = new_fig(top + (b_end - y0) * row_mm + 11)

    def panel(left, width, end, xlim):
        ax = axes_mm(fig, left, top, width, (end - y0) * row_mm)
        ax.set_xlim(*xlim)
        ax.set_ylim(end, y0)
        xgrid(ax)
        return ax

    axa = panel(a_left, a_w, a_end, (-0.07, 0.47))
    axb = panel(b_left, b_w, b_end, (0.02, 0.071))
    zero_line(axa)
    panel_letter(fig, "a", 3.5)
    text_mm(fig, a_left, 3.5, f"Pearson {R}", fontweight="bold")
    panel_letter(fig, "b", 3.5, x_mm=b_left - 4.0)
    text_mm(fig, b_left, 3.5, "RMSE", fontweight="bold")

    drawn = {}
    for ypos, label, method, color in rows:
        for ax, metric, tag in ((axa, P, "a"), (axb, RMSE, "b")):
            read = interval(ax, ypos, *triple(one(T4, method=method, metric=metric)), color=color)
            same(read(), triple(one(S4, method=method, metric=metric)), f"fig4{tag} {method}")
            drawn.setdefault(method, []).append((ax.lines[-1].get_ydata()[0], ax.lines[-1].get_color()
                                                 if ax.lines[-1].get_color() != "auto" else color,
                                                 ax.lines[-1].get_markerfacecolor()))
    for method, (a, b) in drawn.items():
        assert a[0] == b[0] and a[2] == b[2], f"row/colour mismatch across panels: {method}"
        pa = axa.transData.transform((0, a[0]))[1]
        pb = axb.transData.transform((0.03, b[0]))[1]
        assert abs(pa - pb) < 0.5, f"rows not aligned on canvas: {method} {pa} {pb}"

    for ax in (axa, axb):
        ax.set_yticks([])
    axa.set_yticks([r[0] for r in rows], [r[1] for r in rows])
    axa.tick_params(axis="y", length=2.0, pad=2)
    axb.tick_params(axis="y", length=0)
    trans = blended_transform_factory(fig.transFigure, axa.transData)
    for ypos, title in headers:
        axa.text(2.0 / W_MM, ypos, title, transform=trans, fontweight="bold", fontsize=FS_SMALL,
                 va="center", ha="left")

    for ypos, _ in headers[1:]:
        axa.add_line(Line2D([2.0 / W_MM, (a_left + a_w) / W_MM], [ypos - 0.62] * 2, transform=trans,
                            color=LIGHT, lw=0.6, clip_on=False, zorder=0))
        axb.axhline(ypos - 0.62, color=LIGHT, lw=0.6, zorder=0)
    axb.axhline(y_div, color=INK, lw=0.7, ls=(0, (4, 3)))
    axb.text(0.0215, y_oh, "Oracle GT list, stratum mean (no CI)", fontsize=FS_SMALL,
             fontweight="bold", va="center")
    oracle_truth = SUMMARY["posthoc_controls"]["oracle_equal_drug_and_true_magnitude_rmse"]
    for i, (ypos, donor) in enumerate(zip(oracle_y, ("Donor 1", "Donor 2", "Donor 3"))):
        key = dict(method="ORACLE_GT_LIST_DIAGNOSTIC", metric=RMSE, donors_included=donor)
        value = float(one(T4, **key)["estimate"])
        p, = axb.plot([value], [ypos], marker="D", ms=3.8, color=BLACK, ls="none", zorder=4)
        same(p.get_xdata()[0], float(one(S4, **key)["estimate"]), f"fig4b oracle {donor}")
        same(p.get_xdata()[0], oracle_truth[donor]["oracle_stratum_rmse"], f"fig4b oracle stratum mean {donor}")
        axb.text(value + 0.0016, ypos, donor, fontsize=FS_SMALL, va="center")

    axa.set_xlabel(f"Delta natural-log Pearson {R}", labelpad=2)
    axb.set_xlabel("Delta natural-log RMSE", labelpad=2)
    handles = [Line2D([], [], color=INK, marker="o", ms=3.8, lw=1.2, label="Estimate, 95% drug-clustered CI"),
               Line2D([], [], color=BLACK, marker="D", ms=3.8, ls="none", label="Oracle GT list (b only)")]
    leg_top = top + (a_end - y0) * row_mm + 11.0
    fig.legend(handles=handles, loc="upper left", frameon=False,
               bbox_to_anchor=(a_left / W_MM, 1 - leg_top / fig._h_mm),
               borderaxespad=0, borderpad=0, handlelength=1.8, handletextpad=0.5)
    export(fig, "fig4_cap_sensitivity_and_tahoex1")


# ---------------------------------------------------------------- post-export verification

def verify_files():
    import pymupdf as fitz

    report = {}
    for name in ("fig1_frozen_audit_and_causal_gate", "fig2_2x2_qlora_local_decoder_factorial",
                 "fig3_per_drug_heterogeneity", "fig4_cap_sensitivity_and_tahoex1"):
        with Image.open(OUT / f"{name}.png") as im:
            assert im.mode == "RGB" and "transparency" not in im.info, (name, im.mode)
            assert tuple(round(v) for v in im.info["dpi"]) == (DPI, DPI), (name, im.info["dpi"])
            assert im.width == W_PX, (name, im.size)
            png = dict(mode=im.mode, size=im.size, dpi=tuple(round(float(v), 4) for v in im.info["dpi"]))
        with fitz.open(OUT / f"{name}.pdf") as doc:
            page = doc[0]
            fonts = sorted({f[3].split("+")[-1] for f in page.get_fonts()})
            assert fonts and all(f.startswith("Arial") for f in fonts), (name, fonts)
            w_mm, h_mm = page.rect.width / 72 * 25.4, page.rect.height / 72 * 25.4
            assert abs(w_mm - 180) < 0.05, (name, w_mm)
            raster = len(page.get_images())
            assert raster == 0, (name, "raster images in PDF", raster)
        svg = (OUT / f"{name}.svg").read_text(encoding="utf-8")
        assert "<text" in svg and "<image" not in svg
        report[name] = dict(png=png, page_mm=(round(w_mm, 2), round(h_mm, 2)), pdf_fonts=fonts,
                            pdf_raster_images=raster)
    return report


def main():
    fig1()
    fig2()
    order, above, worst5 = fig3()
    fig4()
    report = verify_files()
    for name, info in report.items():
        print(name, info)
    print("values read back from artists and matched to paper_summary.json:", CHECKS["n"])
    print("above FoldLocal baseline (of 28):", {NAMES[k]: v for k, v in above.items()})
    print("five largest mean deficits:", worst5)


if __name__ == "__main__":
    main()
