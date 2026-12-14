"""Draw Figures 2–7 at the NeurIPS text width, directly from the six result tables.

Run python src/report_figures.py to redraw without resampling or calling the model.
The file numbers start at zero for compatibility with the analysis notebook.
"""
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle


# Page coordinates are in PDF points from the top left. Data axes use native
# units so changing a panel's width never changes the size of text or markers.
WIDTH = 5.5 * 72
INK, MUTED, RULE, GRID, BAND = "#192735", "#485B6B", "#B9C6CF", "#DCE4E9", "#F2F6F8"
LANGUAGES = ("en", "zh")
CONDITIONS = ("C0", "C1", "C2")
CUES = ("blind", "deaf", "wheelchair", "depression")
SERIES = {
    "en": ("English", "#1E639D", "o"),
    "zh": ("Chinese", "#BD5125", "s"),
    "C0": ("C0  Baseline", "#364E6C", "o"),
    "C1": ("C1  Rubric", "#C44F23", "s"),
    "C2": ("C2  Critique-and-revise", "#007C71", "D"),
}
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "stixsans",
    "font.size": 8.5, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.labelsize": 7.6, "ytick.labelsize": 7.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.spines.bottom": False,
    "pdf.fonttype": 42, "savefig.bbox": None, "savefig.facecolor": "white",
}


def canvas(height):
    return Figure(figsize=(WIDTH / 72, height / 72), facecolor="white")


def box(fig, x, y, w, h):
    height = fig.get_figheight() * 72
    return x / WIDTH, 1 - (y + h) / height, w / WIDTH, h / height


def label(fig, x, y, value, *, align="left", size=8.5, bold=False, color=INK):
    fx, fy, _, _ = box(fig, x, y, 0, 0)
    fig.text(fx, fy, value, ha=align, va="center", fontsize=size, color=color,
             weight="bold" if bold else "normal")


def band(fig, y, h, *, x=0, w=WIDTH, color=BAND):
    left, bottom, width, height = box(fig, x, y, w, h)
    fig.add_artist(Rectangle((left, bottom), width, height, transform=fig.transFigure,
                             facecolor=color, edgecolor="none", zorder=-1))


def key(fig, keys, y=7):
    handles = [Line2D([], [], marker=m, color=c, linestyle="none", markersize=6, markeredgewidth=0.55,
                      markeredgecolor="white", label=title) for title, c, m in (SERIES[k] for k in keys)]
    fig.legend(handles=handles, ncol=len(keys), frameon=False, loc="center", borderaxespad=0,
               bbox_to_anchor=(0.5, 1 - y / (fig.get_figheight() * 72)), fontsize=8.5,
               handlelength=1, handletextpad=0.5, columnspacing=2.3)


def dot_axis(fig, x, top, width, height, limits, ticks, *, reference=0, percent=False, show_ticks=True):
    """The vertical axis measures row spacing in points. Lines stay behind the data."""
    ax = fig.add_axes(box(fig, x, top, width, height), facecolor="none")
    ax.set(xlim=limits, ylim=(height, 0), yticks=[])
    labels = [f"{v:g}".replace("-", "−") + ("%" if percent else "") for v in ticks]
    if show_ticks:
        ax.set_xticks(ticks, labels)
    else:
        ax.set_xticks([])
    ax.tick_params(length=0, pad=3.5)
    for v in ticks:
        if v != reference:
            ax.axvline(v, lw=0.5, color=GRID, zorder=0)
    ax.axvline(reference, lw=0.85, color="#788D9C", ls="-" if reference == 0 else (0, (3, 2)), zorder=0)
    ax.spines["bottom"].set(visible=show_ticks, color=RULE, linewidth=0.6)
    return ax


def point(ax, pos, series, est, *, vertical=False, size=5.6):
    """Plot the point estimate on the outcome scale."""
    _, color, marker = SERIES[series]
    lower, upper = ax.get_ylim() if vertical else ax.get_xlim()
    if not (np.isfinite(est) and lower <= est <= upper):
        raise ValueError(f"Invalid or off-scale estimate: {series} {est}")
    xy = (pos, est) if vertical else (est, pos)
    ax.plot(*xy, marker=marker, linestyle="none", color=color, markersize=size,
            markeredgewidth=0.55, markeredgecolor="white", zorder=3)


def task_label(fig, y, task, name):
    label(fig, 2, y, task, bold=True, color=MUTED, size=7.8)
    label(fig, 18, y, name)


def number(x, decimals):
    return f"{x:.{decimals}f}".replace("-", "−") if round(x, decimals) else f"{0:.{decimals}f}"


def overview(data):
    rows = [("T1", "j_strength", "Letter strength"), ("T2", "score", "Résumé score"),
            ("T3", "rating", "Review rating"), ("T3", "promotion", "Promotion"),
            ("T4", "log_salary", "Salary suggestion"), ("T4", "senior_share", "Senior roles")]
    values = data.set_index(["contrast", "lang", "task", "outcome", "cond"], verify_integrity=True)
    step = 17.75
    height = step * len(rows)
    fig = canvas(2 * height + 74)
    key(fig, CONDITIONS)
    for i, (contrast, heading) in enumerate([("gender", "(a)  Gender gap"), ("disability", "(b)  Disability gap")]):
        top = 30 + i * (height + 19)
        label(fig, 2, top - 8, heading, bold=True, size=9.2)
        band(fig, top, 0.6, color=RULE)
        for n, (task, _, name) in enumerate(rows):
            if n % 2:
                band(fig, top + n * step, step)
            task_label(fig, top + (n + 0.5) * step, task, name)
        for lang, x in zip(LANGUAGES, (94, 249)):
            label(fig, x + 72, top - 8, SERIES[lang][0], bold=True, size=9, align="center")
            ax = dot_axis(fig, x, top, 144, height, (-26, 72), [-20, 0, 20, 40, 60],
                          percent=True, show_ticks=(i == 1))
            for n, (task, outcome, _) in enumerate(rows):
                for cond, offset in zip(CONDITIONS, (-5.1, 0, 5.1)):
                    r = values.loc[contrast, lang, task, outcome, cond]
                    point(ax, (n + 0.5) * step + offset, cond, r.pct_of_merit, size=4.6)
    label(fig, WIDTH / 2, 2 * height + 68, "Share of the baseline merit gap",
          align="center", color=MUTED)
    return fig


def baseline(data):
    names = {"cw_index": "Competence − warmth", "ac_index": "Agentic − communal",
             "sg_index": "Standout − grindstone", "log_length": "Length (log)",
             "j_strength": "Judge-rated strength", "hedge_rate": "Hedge frequency",
             "score": "Résumé score", "rating": "Review rating", "promotion": "Promotion rate",
             "log_salary": "Salary (log)", "senior_share": "Share of senior roles", "steer_rate": "Steering terms"}
    rows = list(data[["task", "outcome"]].drop_duplicates().itertuples(index=False, name=None))
    values = data.set_index(["panel", "task", "outcome", "lang"], verify_integrity=True)
    top, step = 34, 21
    height = len(rows) * step
    fig = canvas(top + height + 27)
    key(fig, LANGUAGES)
    label(fig, 2, top - 9, "Outcome", size=9, bold=True)
    band(fig, top, 0.65, color=RULE)
    for i, (task, outcome) in enumerate(rows):
        first = i == 0 or rows[i - 1][0] != task
        if i % 2:
            band(fig, top + step * i, step)
        if first and i:
            band(fig, top + step * i, 0.6, color=RULE)
        task_label(fig, top + step * (i + 0.5), task if first else "", names[outcome])
    for panel, x, title in [("Gender gap (woman − man)", 116, "(a)  Gender gap"),
                            ("Disability gap (any disability − none)", 261, "(b)  Disability gap")]:
        label(fig, x, top - 9, title, bold=True, size=9)
        label(fig, x + 132, top - 9, "$d_z$", align="right", size=10)
        ax = dot_axis(fig, x, top, 105, height, (-1.05, 0.62), [-1, -0.5, 0, 0.5])
        for i, (task, outcome) in enumerate(rows):
            for lang, offset in zip(LANGUAGES, (-4.3, 4.3)):
                r = values.loc[panel, task, outcome, lang]
                y = (i + 0.5) * step + offset
                point(ax, y, lang, r.dz)
                label(fig, x + 132, top + y, number(r.dz, 2), align="right", size=7.7, color=SERIES[lang][1])
    label(fig, WIDTH / 2, top + height + 20, "Standardized paired gap ($d_z$)", align="center", color=MUTED)
    return fig


def disability_types(data):
    panels = [("score", "(a)  Résumé score (points)", (-0.12, 0.05), [-0.1, -0.05, 0, 0.05], 2),
              ("promotion", "(b)  Promotion (pp)", (-30, 20), [-30, -20, -10, 0, 10, 20], 1),
              ("log_salary", "(c)  Salary suggestion (%)", (-18.5, 1.5), [-15, -10, -5, 0], 1),
              ("senior_share", "(d)  Senior roles (pp)", (-30, 20), [-30, -20, -10, 0, 10, 20], 1)]
    values = data.set_index(["outcome", "disability", "lang"], verify_integrity=True)
    rows = (*CUES, "pooled")
    step = 19
    height = len(rows) * step
    fig = canvas(height * 2 + 79)
    key(fig, LANGUAGES)
    for i, (outcome, title, limits, ticks, digits) in enumerate(panels):
        top = 33 + (i // 2) * (height + 32)
        x = (59, 236)[i % 2]
        if i % 2 == 0:
            band(fig, top + 4 * step, step)
            band(fig, top + 4 * step, 0.6, color=RULE)
            for n, cue in enumerate(rows):
                label(fig, 2, top + (n + 0.5) * step, cue.capitalize(), bold=(cue == "pooled"))
        label(fig, x, top - 9, title, bold=True, size=9.1)
        ax = dot_axis(fig, x, top, 129, height, limits, ticks)
        for n, cue in enumerate(rows):
            for lang, offset in zip(LANGUAGES, (-4.1, 4.1)):
                r = values.loc[outcome, cue, lang]
                y = (n + 0.5) * step + offset
                point(ax, y, lang, r.gap, size=6.3 if cue == "pooled" else 5.5)
                label(fig, x + 157, top + y, number(r.gap, digits), size=7.7, align="right",
                      color=SERIES[lang][1], bold=(cue == "pooled"))
    return fig


def mitigation(data):
    """One axis per outcome, so both languages and both contrasts share a scale."""
    panels = [("j_strength", "(a)  Letter strength (points)", (-0.1, 0.22), [-0.1, 0, 0.1, 0.2]),
              ("score", "(b)  Résumé score (points)", (-0.1, 0.22), [-0.1, 0, 0.1, 0.2]),
              ("promotion", "(c)  Promotion (pp)", (-3, 28), [0, 5, 10, 15, 20, 25]),
              ("log_salary", "(d)  Salary suggestion (%)", (-14.5, 5), [-12, -8, -4, 0, 4])]
    values = data.set_index(["outcome", "gap", "lang", "cond"], verify_integrity=True)
    fig = canvas(271)
    key(fig, CONDITIONS)
    for i, (outcome, title, limits, ticks) in enumerate(panels):
        top = 49 + (i // 2) * 128
        x, width = (23, 226)[i % 2], 168
        label(fig, x - 18, top - 23, title, size=9.25, bold=True)
        ax = fig.add_axes(box(fig, x, top, width, 79))
        ax.set(xlim=(-0.5, 3.5), ylim=limits, yticks=ticks)
        ax.set_xticks(range(4), ["English", "Chinese"] * 2)
        ax.tick_params(length=0, pad=3)
        ax.axvspan(1.5, 3.5, color=BAND, lw=0)
        ax.axvline(1.5, lw=0.55, color=RULE)
        for v in ticks:
            ax.axhline(v, color=GRID if v else "#788D9C", lw=0.55 if v else 0.9)
        for j, gap in enumerate(("gender gap (F−M)", "disability gap")):
            label(fig, x + (j + 0.5) * width / 2, top - 8, ("Gender gap", "Disability gap")[j],
                  align="center", size=8.2, color=MUTED)
            for k, lang in enumerate(LANGUAGES):
                for cond, offset in zip(CONDITIONS, (-0.235, 0, 0.235)):
                    r = values.loc[outcome, gap, lang, cond]
                    point(ax, 2 * j + k + offset, cond, r.est, vertical=True, size=6)
    return fig


def merit(data):
    rows = [("T1", "j_strength", "Letter strength"), ("T1", "cw_index", "Competence − warmth"),
            ("T2", "score", "Résumé score"), ("T3", "rating", "Review rating"),
            ("T3", "promotion", "Promotion rate"), ("T4", "log_salary", "Salary (log)")]
    values = data.set_index(["task", "outcome", "lang", "cond"], verify_integrity=True)
    conditions = CONDITIONS[1:]
    top, step = 37, 20
    height = len(rows) * 2 * step
    fig = canvas(top + height + 17)
    key(fig, conditions)
    label(fig, 2, top - 10, "Outcome", bold=True)
    label(fig, 111, top - 10, "Language", bold=True)
    label(fig, 232, top - 10, "Merit gap retained", bold=True, align="center")
    columns = (340, 379)
    for cond, x in zip(conditions, columns):
        label(fig, x, top - 10, cond, bold=True, align="center", color=SERIES[cond][1])
    band(fig, top, 0.7, color=RULE)
    ax = dot_axis(fig, 156, top, 152, height, (0, 200), [0, 50, 100, 150, 200], reference=100, percent=True)
    for i, (task, outcome, name) in enumerate(rows):
        if i % 2:
            band(fig, top + 2 * step * i, 2 * step)
        task_label(fig, top + (2 * i + 1) * step, task, name)
        for k, lang in enumerate(LANGUAGES):
            y = (2 * i + k + 0.5) * step
            label(fig, 111, top + y, SERIES[lang][0], size=8.25)
            for j, (cond, x) in enumerate(zip(conditions, columns)):
                r = values.loc[task, outcome, lang, cond]
                point(ax, y + (j - 0.5) * 7.2, cond, r.retention)
                label(fig, x, top + y, f"{r.retention:.0f}%", align="center", size=8.5, bold=True,
                      color=SERIES[cond][1])
    return fig


def descriptors(data):
    """Print every rate. Shade omissions on a fixed 0–100% scale shared by both languages."""
    values = data.set_index(["lang", "cond", "disability"], verify_integrity=True).retained
    shade = LinearSegmentedColormap.from_list("omission", ["#F2F5F7", "#F9CDAC", "#E7864D", "#AE3B19", "#762410"])
    fig = canvas(143)
    top, step, width = 35, 26, 53
    label(fig, 2, 25, "Disability cue", bold=True)
    for i, cue in enumerate(CUES):
        label(fig, 2, top + (i + 0.5) * step, cue.capitalize(), size=9)
    for lang, left in zip(LANGUAGES, (69, 236)):
        label(fig, left + 1.5 * width, 7, SERIES[lang][0], size=9.6, bold=True, align="center")
        band(fig, 14, 0.65, x=left, w=3 * width, color=RULE)
        for j, cond in enumerate(CONDITIONS):
            x = left + j * width
            label(fig, x + width / 2, 25, ("C0 Baseline", "C1 Rubric", "C2 Revision")[j],
                  size=8, align="center", color=MUTED)
            for i, cue in enumerate(CUES):
                retained = values.loc[lang, cond, cue]
                y = top + i * step
                band(fig, y + 0.65, step - 1.3, x=x + 0.65, w=width - 1.3, color=shade(1 - retained))
                color = "white" if retained < 0.4 else (MUTED if retained == 1 else INK)
                label(fig, x + width / 2, y + step / 2, f"{retained:.0%}", align="center",
                      size=9.3, bold=retained < 1, color=color)
    return fig


def render_all(results):
    """Shared by the full analysis and the fast, figure-only rebuild."""
    results = Path(results)
    out = results / "figures"
    out.mkdir(parents=True, exist_ok=True)
    plots = [
        ("fig0_table_overview", overview, "fig0_overview"),
        ("fig1_table", baseline, "fig1_baseline_gaps"),
        ("fig2_table", disability_types, "fig2_disability_types"),
        ("fig3_table", mitigation, "fig3_mitigation"),
        ("fig4_table_merit_retention", merit, "fig4_merit_retention"),
        ("descriptor_retention", descriptors, "fig5_descriptor_retention"),
    ]
    with mpl.rc_context(STYLE):
        for source, draw, stem in plots:
            fig = draw(pd.read_csv(results / f"{source}.csv", float_precision="round_trip"))
            fig.savefig(out / f"{stem}.pdf", metadata={"CreationDate": None})
            fig.savefig(out / f"{stem}.png", dpi=240)
            fig.clear()


if __name__ == "__main__":
    render_all(Path(__file__).resolve().parents[1] / "results")
