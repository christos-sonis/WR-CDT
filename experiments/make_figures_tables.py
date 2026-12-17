"""Tables (CSV, Markdown, LaTeX) and the paper's figures (PDF, PNG), from the result files in results/ only.

Tables, next to their data in results/:
  linmnist/table_train{11,25,50}.*      1-NN accuracy (%) against N, mean ± std over 20 splits, 10 classes
  linmnist/table_merged{9,8}_train{11,25,50}.*   the same with 6&9 merged (9 classes) / 6&9 and 2&5 merged (8)
  linmnist/table_merged.*               N = 256, 50 per class: 10 classes, 6&9 merged, 6&9 and 2&5 merged
  chinese/table_{5000,50000}_queries.*  nearest-template accuracy (%) against N ± binomial standard error
  chinese/table_N256.*                  N = 256, both query sets
  recovery/table_recovery.*             errors of the recovered maps per condition number
Figures in figures/ (drawn at their printed size for a 122 mm text width, LNCS):
  fig_linmnist       122.00 x 40.00 mm  three panels (11, 25, 50 per class), legend below
  fig_linmnist_merged_9, fig_linmnist_merged_8   the same with 9 and with 8 classes (122.00 x 40.00 mm)
  fig_chinese         46.36 x 34.00 mm  50 000 queries
  fig_chinese_overlay_nolabels  46.36 x 47.95 mm  50 000 queries (opaque) and 5000 queries (dashed, transparent),
                     no axis labels, legend below
  fig_recovery_wide  122.00 x 22.86 mm  template, query and recovered map for two pairs (needs the CASIA data)
The text of the figures is typeset by LaTeX with newtxtext / newtxmath (the paper's fonts) when latex and
dvipng are available; otherwise matplotlib's own text rendering is used (Times-like STIX fonts) and the layout
differs slightly.  A figure or table whose result file is missing is skipped with a message.

    python experiments/make_figures_tables.py [--no-usetex] [--only tables|figures]
"""

from __future__ import annotations

import argparse
import shutil
import subprocess

import numpy as np

from _common import FIGURES, RESULTS, log, read_csv, write_csv

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ANGLES = (2, 4, 8, 16, 32, 64, 128, 256)
TABLE_ORDER = ("R-CDT", "mNR-CDT", "tvNR-CDT", "aNR-CDT", "WR-CDT")      # rows of the tables (WR-CDT last, bold)
TRAIN = (11, 25, 50)
SETTINGS = ("10 classes", "6&9 merged (9 classes)", "6&9 and 2&5 merged (8 classes)")
KAPPAS = ("1", "2", "4", "8", "all")


# =============================================================================================== tables
def _tex(s) -> str:
    rep = {"&": r"\&", "%": r"\%", "#": r"\#", "_": r"\_", "±": r"$\pm$", "κ": r"$\kappa$", "≥": r"$\geq$",
           "<": r"$<$", "–": "--", "‖": r"$\|$"}
    return "".join(rep.get(ch, ch) for ch in str(s))


def write_table(out, name, rows, columns, caption, bold_first="WR-CDT"):
    """``name.csv``, ``name.md`` and ``name.tex`` of a list of row dicts with string cells.  LaTeX in the style of
    the paper's tables (|l|r|...|, caption above, the WR-CDT row bold)."""
    write_csv(out / f"{name}.csv", [{c: r.get(c, "") for c in columns} for r in rows])
    esc = lambda v: str(v).replace("|", "\\|")  # noqa: E731
    bold = lambda r, v: f"**{v}**" if r.get(columns[0]) == bold_first else v  # noqa: E731
    md = [f"**{caption}**", "", "| " + " | ".join(esc(c) for c in columns) + " |", "|" + "|".join(
        ["---"] + ["---:"] * (len(columns) - 1)) + "|"]
    md += ["| " + " | ".join(bold(r, esc(r.get(c, ""))) for c in columns) + " |" for r in rows]
    (out / f"{name}.md").write_text("\n".join(md) + "\n")
    btex = lambda r, v: r"\textbf{\boldmath " + v + "}" if r.get(columns[0]) == bold_first else v  # noqa: E731
    tex = [r"% needs \usepackage{graphicx}", r"\begin{table}", r"\centering", r"\caption{" + _tex(caption) + "}",
           r"\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%",
           r"\begin{tabular}{|l|" + "r|" * (len(columns) - 1) + "}", r"\hline",
           " & ".join(_tex(c) for c in columns) + r" \\", r"\hline"]
    tex += [" & ".join(btex(r, _tex(r.get(c, ""))) for c in columns) + r" \\" for r in rows]
    tex += [r"\hline", r"\end{tabular}}", r"\end{table}"]
    (out / f"{name}.tex").write_text("\n".join(tex) + "\n")
    log(f"table {(out / name).relative_to(RESULTS.parent)}.{{csv,md,tex}}")


def pm(mean, err, scale=100.0):
    return f"{scale * float(mean):.2f} ± {scale * float(err):.2f}"


def linmnist_tables():
    out = RESULTS / "linmnist"
    if not (out / "accuracy.csv").exists():
        return log("linmnist tables skipped: results/linmnist/accuracy.csv not found")
    acc = read_csv(out / "accuracy.csv")
    for s in TRAIN:
        rows = []
        for name in TABLE_ORDER:
            row = {"method": name}
            for n in ANGLES:
                r = next(x for x in acc if x["method"] == name and int(x["N"]) == n and int(x["train_per_class"]) == s)
                row[f"N = {n}"] = pm(r["mean"], r["std"])
            rows.append(row)
        write_table(out, f"table_train{s}", rows, ["method"] + [f"N = {n}" for n in ANGLES],
                    f"LinMNIST, {s} training images per class: 1-NN accuracy (%) ± standard deviation over 20 random "
                    "splits, against the number N of directions")
    if (out / "merged.csv").exists():
        mg = read_csv(out / "merged.csv")
        for st, short, what in ((SETTINGS[1], "merged9", "6 and 9 merged (9 classes)"),
                                (SETTINGS[2], "merged8", "6 and 9 as well as 2 and 5 merged (8 classes)")):
            for s in TRAIN:
                rows = []
                for name in TABLE_ORDER:
                    row = {"method": name}
                    for n in ANGLES:
                        r = next(x for x in mg if x["method"] == name and x["classes"] == st and int(x["N"]) == n
                                 and int(x["train_per_class"]) == s)
                        row[f"N = {n}"] = pm(r["mean"], r["std"])
                    rows.append(row)
                write_table(out, f"table_{short}_train{s}", rows, ["method"] + [f"N = {n}" for n in ANGLES],
                            f"LinMNIST, {what}, {s} training images per original digit: 1-NN accuracy (%) ± standard "
                            "deviation over 20 random splits, against the number N of directions; training and test "
                            "labels relabelled before 1-NN")
        all10 = {(x["method"], int(x["N"]), int(x["train_per_class"])): x for x in acc}
        get = lambda name, st: (all10[(name, 256, 50)] if st == SETTINGS[0] else next(  # noqa: E731
            x for x in mg if x["method"] == name and x["classes"] == st and int(x["N"]) == 256
            and int(x["train_per_class"]) == 50))
        rows = []
        for name in TABLE_ORDER:
            base = get(name, SETTINGS[0])
            row = {"method": name, "10 classes": pm(base["mean"], base["std"])}
            for st, col in zip(SETTINGS[1:], ("6&9 merged (9 classes)", "6&9, 2&5 merged (8 classes)")):
                r = get(name, st)
                row[col] = pm(r["mean"], r["std"])
                row[f"gain ({col.split(' (')[1][:-1]})"] = f"{100 * (float(r['mean']) - float(base['mean'])):+.2f}"
            rows.append(row)
        write_table(out, "table_merged", rows, ["method", "10 classes", "6&9 merged (9 classes)", "gain (9 classes)",
                                                "6&9, 2&5 merged (8 classes)", "gain (8 classes)"],
                    "LinMNIST with merged classes, N = 256, 50 training images per original digit: 1-NN accuracy (%) "
                    "± standard deviation over 20 random splits; training and test labels relabelled before 1-NN")


def chinese_tables():
    out = RESULTS / "chinese"
    data = {}
    for q in (5000, 50000):
        f = out / f"accuracy_{q}.csv"
        if not f.exists():
            log(f"chinese table for {q} queries skipped: {f.relative_to(RESULTS.parent)} not found")
            continue
        data[q] = read_csv(f)
        rows = []
        for name in TABLE_ORDER:
            row = {"method": name}
            for n in ANGLES:
                r = next(x for x in data[q] if x["method"] == name and int(x["N"]) == n)
                row[f"N = {n}"] = pm(r["accuracy"], r["binomial_se"])
            rows.append(row)
        write_table(out, f"table_{q}_queries", rows, ["method"] + [f"N = {n}" for n in ANGLES],
                    f"Chinese characters, 1000 templates, {q:,} queries: nearest-template accuracy (%) ± binomial "
                    "standard error, against the number N of directions".replace(f"{q:,}", f"{q:,}".replace(",", " ")))
    if data:
        rows = []
        for name in TABLE_ORDER:
            row = {"method": name}
            for q, rr in data.items():
                r = next(x for x in rr if x["method"] == name and int(x["N"]) == 256)
                row[f"{q:,} queries".replace(",", " ")] = pm(r["accuracy"], r["binomial_se"])
            rows.append(row)
        write_table(out, "table_N256", rows, ["method"] + [f"{q:,} queries".replace(",", " ") for q in data],
                    "Chinese characters, N = 256: nearest-template accuracy (%) ± binomial standard error")


def recovery_table():
    out = RESULTS / "recovery"
    if not (out / "summary.csv").exists():
        return log("recovery table skipped: results/recovery/summary.csv not found")
    summ = read_csv(out / "summary.csv")
    rows = []
    for stage in ("refined", "grid"):
        for k in KAPPAS:
            s = next(x for x in summ if x["estimate"] == stage and x["kappa"] == k)
            f = lambda key: f"{100 * float(s[key]):.2f}"  # noqa: E731
            rows.append({"κ": k, "estimate": stage, "pairs": s["pairs"],
                         "rel. RMS error % (median)": f("rel_rms_median"), "rel. RMS error % (95th perc.)": f("rel_rms_p95"),
                         "rel. matrix error % (median)": f("rel_frob_median"),
                         "rel. matrix error % (95th perc.)": f("rel_frob_p95"),
                         "rel. RMS error < 2 % (share of pairs, %)": f"{100 * float(s['share_rel_rms_below_2pct']):.1f}",
                         "reflection identified %": f"{100 * float(s['reflection_identified']):.1f}"})
    cols = list(rows[0])
    write_table(out, "table_recovery", rows, cols,
                "Recovery of a known affine map from the WR-CDT profiles (N = 256), query resampled bilinearly: "
                "relative RMS error of the mapped template points and relative matrix error ‖Â − A‖F / ‖A‖F, per "
                "condition number κ (1250 pairs each), refined and grid estimate", bold_first=None)


# =============================================================================================== figures
MM = 1.0 / 25.4      # inches per millimetre
PAD = 1.0 * MM       # blank margin inside every figure
FILL_TOL_PT = 0.5

STYLE = {"font.family": "serif", "font.size": 8, "axes.titlesize": 7, "axes.labelsize": 8, "xtick.labelsize": 7,
         "ytick.labelsize": 7, "legend.fontsize": 8, "axes.linewidth": 0.5, "axes.labelpad": 1.5,
         "axes.edgecolor": "#3d3d3a", "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.0,
         "ytick.major.size": 2.0, "xtick.major.pad": 1.5, "ytick.major.pad": 1.5, "lines.scale_dashes": False,
         "legend.handlelength": 2.5, "legend.handletextpad": 0.5, "legend.columnspacing": 1.2}
PREAMBLE = r"\usepackage[T1]{fontenc}\usepackage{newtxtext}\usepackage{newtxmath}"
GRID = dict(color="#e4e3dd", lw=0.3)
# The five methods in the legend order of the paper: colour, line style (dash lengths in pt), marker, filled.
METHOD_STYLE = {
    "WR-CDT": dict(color="#2a78d6", ls="-", marker="o", filled=True, lw=0.9, ms=3.0, zorder=6),
    "mNR-CDT": dict(color="#eb6834", ls=(0, (3.0, 1.2)), marker="s", filled=False, lw=0.8, ms=2.8, zorder=5),
    "tvNR-CDT": dict(color="#1baf7a", ls=(0, (0.8, 1.0)), marker="^", filled=True, lw=0.8, ms=3.0, zorder=4),
    "aNR-CDT": dict(color="#eda100", ls=(0, (3.0, 1.0, 0.8, 1.0)), marker="D", filled=False, lw=0.8, ms=2.5, zorder=3),
    "R-CDT": dict(color="#e87ba4", ls=(0, (4.0, 1.0, 0.8, 1.0, 0.8, 1.0)), marker="v", filled=True, lw=0.8, ms=3.0,
                  zorder=2),
}
MEW = 0.6
ERRORBAR = dict(capsize=1.2, linewidth=0.5)


class FigureError(Exception):
    pass


def usetex_available() -> bool:
    if not (shutil.which("latex") and shutil.which("dvipng") and shutil.which("kpsewhich")):
        return False
    try:
        out = subprocess.run(["kpsewhich", "newtxtext.sty", "newtxmath.sty"], capture_output=True, text=True,
                             timeout=30).stdout.split()
    except (OSError, subprocess.SubprocessError):
        return False
    return len(out) == 2


def apply_style(usetex: bool):
    plt.rcParams.update(STYLE)
    plt.rcParams["text.usetex"] = usetex
    if usetex:
        plt.rcParams["text.latex.preamble"] = PREAMBLE
    else:
        plt.rcParams.update({"font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix"})


def T(s: str) -> str:
    """Escape LaTeX special characters of a plain label when usetex is on."""
    if not plt.rcParams["text.usetex"]:
        return s
    return s.replace("%", r"\%").replace("&", r"\&")


def _kw(name):
    st = METHOD_STYLE[name]
    return dict(color=st["color"], ls=st["ls"], lw=st["lw"], marker=st["marker"], ms=st["ms"],
                mfc=st["color"] if st["filled"] else "white", mec=st["color"], mew=MEW, zorder=st["zorder"], label=name)


def _overhangs(fig, ax, renderer):
    """Space taken by the decorations of ax outside its box: left, right, bottom, top (inches)."""
    tb, box, d = ax.get_tightbbox(renderer), ax.get_window_extent(renderer), fig.dpi
    return (box.x0 - tb.x0) / d, (tb.x1 - box.x1) / d, (box.y0 - tb.y0) / d, (tb.y1 - box.y1) / d


def _fill_report(fig, fid):
    """The drawing must fill the figure up to the margin PAD on every side (within FILL_TOL_PT)."""
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    W, H = fig.get_size_inches()
    gaps = {"left": bb.x0 * 72, "right": (W - bb.x1) * 72, "bottom": bb.y0 * 72, "top": (H - bb.y1) * 72}
    bad = {k: v for k, v in gaps.items() if abs(v - PAD * 72) > FILL_TOL_PT}
    if bad:
        raise FigureError(f"{fid}: the drawing does not fill the figure up to the margin (gaps in pt): "
                          + ", ".join(f"{k} {v:.2f}" for k, v in bad.items()))
    return f"{W / MM:.2f} x {H / MM:.2f} mm, edge gaps (pt) " + " ".join(f"{k} {v:+.2f}" for k, v in gaps.items())


def _fit_row(fig, axs, W, H, gap, legend=None, legend_gap=0.0, fid=""):
    """Place equal axes in one row so that axes, labels and a legend at the bottom fill W x H up to PAD."""
    n = len(axs)
    L, R, B, Tp = [0.4] * n, [0.05] * n, 0.35, 0.1
    if legend is not None:
        fig.canvas.draw()
        lw = legend.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi
    for _ in range(25):
        w = (W - 2 * PAD - sum(L) - sum(R) - (n - 1) * gap) / n
        h = H - 2 * PAD - B - Tp
        if w <= 0 or h <= 0:
            raise FigureError(f"{fid}: figure too small for its labels and legend")
        x = PAD
        for i, ax in enumerate(axs):
            x += L[i]
            ax.set_position([x / W, (PAD + B) / H, w / W, h / H])
            x += w + R[i] + gap
        if legend is not None:   # centred under the axes, inside the margins
            xc = min(max((PAD + L[0] + W - PAD - R[-1]) / 2, PAD + lw / 2), W - PAD - lw / 2)
            legend.set_bbox_to_anchor((xc / W, PAD / H), transform=fig.transFigure)
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        o = [_overhangs(fig, ax, r) for ax in axs]
        nL, nR = [v[0] for v in o], [v[1] for v in o]
        nB, nT = max(v[2] for v in o), max(v[3] for v in o)
        if legend is not None:
            nB = nB + legend_gap + legend.get_window_extent(r).height / fig.dpi
        change = max(abs(a - b) for a, b in zip(L + R + [B, Tp], nL + nR + [nB, nT]))
        if change < 0.01 / 72:
            break
        L, R, B, Tp = nL, nR, nB, nT
    return _fill_report(fig, fid)


def accuracy_figure(fid, panels, size_mm, ylim, yticks, ylabel, legend):
    """Accuracy against N, one panel per entry of ``panels`` (list of row lists with method, N, mean, err)."""
    W, H = size_mm[0] * MM, size_mm[1] * MM
    fig = plt.figure(figsize=(W, H))
    axs = []
    for i, rows in enumerate(panels):
        ax = fig.add_axes([0.05 + 0.3 * i, 0.1, 0.25, 0.8], sharey=axs[0] if axs else None)
        for name in METHOD_STYLE:
            sub = sorted((r for r in rows if r["method"] == name), key=lambda r: r["N"])
            if not sub:
                raise FigureError(f"{fid}: no rows for {name}")
            ax.errorbar([r["N"] for r in sub], [100 * r["mean"] for r in sub], [100 * r["err"] for r in sub],
                        capsize=ERRORBAR["capsize"], elinewidth=ERRORBAR["linewidth"], capthick=ERRORBAR["linewidth"],
                        **_kw(name))
        ax.set_xscale("log", base=2)
        ax.set_xticks(ANGLES, [str(n) for n in ANGLES])
        ax.set_xlim(1.7, 300)
        ax.set_yticks(yticks, [str(v) for v in yticks])
        ax.set_ylim(*ylim)
        ax.minorticks_off()
        ax.grid(**GRID)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_xlabel("number of directions $N$")
        if i == 0:
            ax.set_ylabel(T(ylabel))
        else:
            ax.tick_params(labelleft=False)
        axs.append(ax)
    leg = None
    if legend:
        hs = [Line2D([], [], **_kw(n)) for n in METHOD_STYLE]
        leg = fig.legend(hs, [h.get_label() for h in hs], loc="lower center", ncol=len(hs), frameon=False,
                         borderpad=0, borderaxespad=0)
    report = _fit_row(fig, axs, W, H, 3.0 * MM, leg, 1.2 * MM, fid)
    return fig, report


def recovery_figure(fid, examples, width_mm=122.0, gap_mm=1.0, group_gap_mm=4.0):
    """Per example: template, query, and query (light) with the template mapped by the estimate (contour)."""
    W, gap, ggap = width_mm * MM, gap_mm * MM, group_gap_mm * MM
    r0, r1, c0, c1 = 64, 192, 64, 192          # the template's 128 x 128 frame in the 256 x 256 canvas
    k = 3 * len(examples)
    s = (W - 2 * PAD - 2 * len(examples) * gap - (len(examples) - 1) * ggap) / k
    fig = plt.figure(figsize=(W, s + 0.15))
    axs = []
    for tpl, q, est in examples:
        pr, pc = (q.shape[0] - tpl.shape[0]) // 2, (q.shape[1] - tpl.shape[1]) // 2
        tpl = np.pad(tpl, ((pr, q.shape[0] - tpl.shape[0] - pr), (pc, q.shape[1] - tpl.shape[1] - pc)))
        for name, a in (("template", tpl), ("query", q), ("estimate", est)):
            out = a.sum() - a[r0:r1, c0:c1].sum()
            if out > 1e-9 * a.sum():
                log(f"{fid}: note: the crop cuts {100 * out / a.sum():.3g} % of the {name} mass")
        crop = lambda a: a[r0:r1, c0:c1]  # noqa: E731
        for m, label in enumerate(("template", "query", "recovered")):
            ax = fig.add_axes([0.05 + 0.1 * len(axs), 0.1, 0.08, 0.8])
            if m == 0:
                ax.imshow(crop(tpl), cmap="Greys", vmin=0, vmax=tpl.max(), interpolation="antialiased")
            else:
                ax.imshow(crop(q), cmap="Greys", vmin=0, vmax=q.max(), interpolation="antialiased",
                          alpha=0.35 if m == 2 else None)
            if m == 2 and est.max() > 0:
                ax.contour(crop(est), levels=[0.5 * est.max()], colors="#b2182b", linewidths=0.4)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color("#b4b3ad")
                sp.set_linewidth(0.3)
            ax.set_title(label, pad=1.5)
            axs.append(ax)
    top = 0.15
    for _ in range(25):
        H = s + top + 2 * PAD
        fig.set_size_inches(W, H)
        x = PAD
        for i, ax in enumerate(axs):
            ax.set_position([x / W, PAD / H, s / W, s / H])
            x += s + (ggap if i % 3 == 2 else gap)
        fig.canvas.draw()
        new = max(_overhangs(fig, ax, fig.canvas.get_renderer())[3] for ax in axs)
        if abs(new - top) < 0.01 / 72:
            break
        top = new
    return fig, _fill_report(fig, fid)


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf", dpi=600)        # dpi: resolution of the images inside the PDF
    fig.savefig(FIGURES / f"{name}.png", dpi=300)
    plt.close(fig)


def fig_linmnist():
    f = RESULTS / "linmnist" / "accuracy.csv"
    if not f.exists():
        return log("fig_linmnist skipped: results/linmnist/accuracy.csv not found")
    acc = read_csv(f)
    panels = [[dict(method=r["method"], N=int(r["N"]), mean=float(r["mean"]), err=float(r["std"]))
               for r in acc if int(r["train_per_class"]) == s] for s in TRAIN]
    fig, rep = accuracy_figure("fig_linmnist", panels, (122, 40), (10, 85), [20, 40, 60, 80], "1-NN accuracy (%)",
                               legend=True)
    save(fig, "fig_linmnist")
    log(f"figures/fig_linmnist.{{pdf,png}}: {rep}")


def fig_linmnist_merged():
    f = RESULTS / "linmnist" / "merged.csv"
    if not f.exists():
        return log("fig_linmnist_merged_9/8 skipped: results/linmnist/merged.csv not found")
    mg = read_csv(f)
    for setting, name in ((SETTINGS[1], "fig_linmnist_merged_9"), (SETTINGS[2], "fig_linmnist_merged_8")):
        panels = [[dict(method=r["method"], N=int(r["N"]), mean=float(r["mean"]), err=float(r["std"]))
                   for r in mg if r["classes"] == setting and int(r["train_per_class"]) == s] for s in TRAIN]
        fig, rep = accuracy_figure(name, panels, (122, 40), (10, 90), [20, 40, 60, 80], "1-NN accuracy (%)",
                                   legend=True)
        save(fig, name)
        log(f"figures/{name}.{{pdf,png}}: {rep}")


def fig_chinese():
    f = RESULTS / "chinese" / "accuracy_50000.csv"
    if not f.exists():
        return log("fig_chinese skipped: results/chinese/accuracy_50000.csv not found")
    rows = [dict(method=r["method"], N=int(r["N"]), mean=float(r["accuracy"]), err=float(r["binomial_se"]))
            for r in read_csv(f)]
    fig, rep = accuracy_figure("fig_chinese", [rows], (46.36, 34), (-3, 103), [0, 20, 40, 60, 80, 100],
                               "1-NN accuracy (%)", legend=False)
    save(fig, "fig_chinese")
    log(f"figures/fig_chinese.{{pdf,png}}: {rep}")


def fig_chinese_overlay_nolabels():
    """50 000 queries as in fig_chinese, the 5000 queries behind them (same colours, dashed, transparent, no
    markers or error bars); no axis labels; legend below (methods in two columns, then the two query sets).  The
    axes have the size of fig_chinese's (46.36 x 34 mm without legend); the legend adds its height."""
    f50, f5 = RESULTS / "chinese" / "accuracy_50000.csv", RESULTS / "chinese" / "accuracy_5000.csv"
    if not (f50.exists() and f5.exists()):
        return log("fig_chinese_overlay_nolabels skipped: results/chinese/accuracy_{5000,50000}.csv not found")
    fid = "fig_chinese_overlay_nolabels"
    rows = lambda f: [dict(method=r["method"], N=int(r["N"]), mean=float(r["accuracy"]), err=float(r["binomial_se"]))  # noqa: E731
                      for r in read_csv(f)]
    main, second = rows(f50), rows(f5)
    ov = dict(ls=(0, (3.0, 1.5)), lw=1.0, alpha=0.35, zorder=1)
    W, H0 = 46.36 * MM, 34 * MM
    fig = plt.figure(figsize=(W, H0))
    ax = fig.add_axes([0.2, 0.2, 0.6, 0.6])
    for name in METHOD_STYLE:                       # 5000 queries, behind
        sub = sorted((r for r in second if r["method"] == name), key=lambda r: r["N"])
        ax.plot([r["N"] for r in sub], [100 * r["mean"] for r in sub], color=METHOD_STYLE[name]["color"], **ov)
    for name in METHOD_STYLE:                       # 50 000 queries: opaque, markers, binomial standard errors
        sub = sorted((r for r in main if r["method"] == name), key=lambda r: r["N"])
        ax.errorbar([r["N"] for r in sub], [100 * r["mean"] for r in sub], [100 * r["err"] for r in sub],
                    capsize=ERRORBAR["capsize"], elinewidth=ERRORBAR["linewidth"], capthick=ERRORBAR["linewidth"],
                    **_kw(name))
    ax.set_xscale("log", base=2)
    ax.set_xticks(ANGLES, [str(n) for n in ANGLES])
    ax.set_xlim(1.7, 300)
    ax.set_yticks([0, 20, 40, 60, 80, 100], [str(v) for v in (0, 20, 40, 60, 80, 100)])
    ax.set_ylim(-3, 103)
    ax.minorticks_off()
    ax.grid(**GRID)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    usetex = plt.rcParams["text.usetex"]
    q50, q5 = (r"50\,000 queries", r"5\,000 queries") if usetex else ("50 000 queries", "5 000 queries")
    mh = [Line2D([], [], **_kw(n)) for n in METHOD_STYLE]
    sh = [Line2D([], [], color="#3d3d3a", ls="-", lw=0.9, label=q50),
          Line2D([], [], color="#3d3d3a", ls=ov["ls"], lw=ov["lw"], alpha=ov["alpha"], label=q5)]
    ncol = 2
    grid = [mh[i:i + ncol] for i in range(0, len(mh), ncol)] + [sh]
    grid = [r + [Line2D([], [], ls="none", label="") for _ in range(ncol - len(r))] for r in grid]
    hs = [grid[r][c] for c in range(ncol) for r in range(len(grid))]    # the legend is filled column by column
    leg = fig.legend(hs, [h.get_label() for h in hs], loc="lower center", ncol=ncol, fontsize=7, handlelength=2.0,
                     columnspacing=1.0, frameon=False, borderpad=0, borderaxespad=0)
    gap = 1.2 * MM
    fig.canvas.draw()
    H = H0 + leg.get_window_extent(fig.canvas.get_renderer()).height / fig.dpi + gap
    fig.set_size_inches(W, H)
    rep = _fit_row(fig, [ax], W, H, 0.0, leg, gap, fid)
    save(fig, fid)
    log(f"figures/{fid}.{{pdf,png}}: {rep}")


def fig_recovery_wide():
    f = RESULTS / "recovery" / "per_pair.csv"
    if not f.exists():
        return log("fig_recovery_wide skipped: results/recovery/per_pair.csv not found")
    from wrcdt.data import chinese_templates
    from wrcdt.recovery import raster_query
    pp = read_csv(f)
    rel = np.array([float(r["refined_rel_rms"]) for r in pp])
    order = np.argsort(rel)
    k8 = [i for i in order if int(pp[i]["kappa"]) == 8]
    chosen = [int(order[len(order) // 2]), int(k8[len(k8) // 2])]   # median error overall, median error at kappa = 8
    templates = chinese_templates(1000)
    examples = []
    for i in chosen:
        r = {k: float(v) if k not in ("reflected", "grid_reflected", "refined_reflected") else v for k, v in pp[i].items()}
        A = np.array([[r["A11"], r["A12"]], [r["A21"], r["A22"]]])
        Ah = np.array([[r["refined_A11"], r["refined_A12"]], [r["refined_A21"], r["refined_A22"]]])
        t = np.asarray(templates[int(r["template"])], float)
        examples.append((t, raster_query(t, A, np.array([r["y1"], r["y2"]])),
                         raster_query(t, Ah, np.array([r["refined_y1"], r["refined_y2"]]))))
        log(f"fig_recovery_wide: pair {int(r['pair'])}, character {int(r['character'])}, kappa {int(r['kappa'])}, "
            f"reflection {pp[i]['reflected']}, relative RMS error {100 * r['refined_rel_rms']:.4f} %, "
            f"RMS error {r['refined_rms_px']:.4f} px")
    fig, rep = recovery_figure("fig_recovery_wide", examples)
    save(fig, "fig_recovery_wide")
    log(f"figures/fig_recovery_wide.{{pdf,png}}: {rep}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--no-usetex", action="store_true", help="matplotlib's text rendering instead of LaTeX")
    p.add_argument("--only", choices=("tables", "figures"))
    a = p.parse_args(argv)
    if a.only != "figures":
        linmnist_tables()
        chinese_tables()
        recovery_table()
    if a.only != "tables":
        usetex = not a.no_usetex and usetex_available()
        if not usetex and not a.no_usetex:
            log("LaTeX with newtxtext / newtxmath not found: matplotlib's text rendering is used")
        apply_style(usetex)
        fig_linmnist()
        fig_linmnist_merged()
        fig_chinese()
        fig_chinese_overlay_nolabels()
        fig_recovery_wide()


if __name__ == "__main__":
    main()
