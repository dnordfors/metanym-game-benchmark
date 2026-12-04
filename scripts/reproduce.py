"""Rebuilds the paper's tables and its benchmark figure from the files in data/, and checks the tables against
expected/tables.md, which holds them as printed in the paper.

    python scripts/reproduce.py

Writes out/tables.md, out/benchmark_correlations.png and out/own_company.png, and prints the size of the average context
template and the own-company preference (section 5). The
intervals come from seeded resamples drawn in the order of the rows in data/, so they repeat exactly.
"""
import csv
import itertools
import statistics as st
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parents[1]
DATA, OUT = HERE / "data", HERE / "out"
SCORE_SEED, SCORE_RESAMPLES = 20261110, 2000       # a model's score interval: resampling its (run, template) units
CORR_SEED, CORR_RESAMPLES = 20261109, 10_000       # a correlation's interval: resampling the models
BOARDS = ["GPQA Diamond (Vals.ai)", "MMLU-Pro (Vals.ai)", "SimpleQA Verified (Epoch AI)", "LMArena, text",
          "AA Intelligence Index", "AA Coding Index", "AA Agentic Index"]
GAME_ROW = "Metanym Game"
PARTS = 5                                          # a portfolio: five context templates of five parallel contexts each
LOW = 4                                            # a low rating, for the agreement on weak parallel contexts
MIN_VALUES = 3                                     # the common ability needs values on three benchmarks or more
OWN_SEED, OWN_RESAMPLES = 20261108, 2000           # the own-company preference: resamples of the models
SHARE_SEED, SHARE_RESAMPLES = 20261203, 5000       # the sources of a score's uncertainty: resamples of the models
PANELS = ["GPQA Diamond (Vals.ai)", "MMLU-Pro (Vals.ai)", "LMArena, text",      # top row: the best-known benchmarks
          "AA Coding Index", "AA Intelligence Index", "AA Agentic Index"]     # bottom row: of the others, those that agree best


def read(name):
    with open(DATA / name, newline="") as f:
        return list(csv.DictReader(f))


def number(s):
    return float(s) if "." in s else int(s)


def scores(ratings, roster, templates):
    """Each model's score, the plain average of the council's ratings of its portfolios, with its 95% interval. A part
    a portfolio does not hold gets the lowest rating the same judge gave the parts it holds: a missing parallel context
    the lowest of its context template, a missing context template the lowest of the portfolio."""
    size = {(t["run"], t["model"], int(t["template"])): int(t["parallel_contexts"]) for t in templates}
    given = {}                                     # (run, judge, model) -> template -> ratings, in file order
    for r in ratings:
        given.setdefault((r["run"], r["judge"], r["model"]), {}).setdefault(int(r["template"]), []).append(number(r["rating"]))
    units = {}                                     # model -> (run, template) -> ratings, the missing parts included
    for (run, judge, model), g in given.items():
        lowest = min(x for v in g.values() for x in v)
        for t in range(1, PARTS + 1):
            have, n = g.get(t, []), size.get((run, model, t), 0)   # not-a-fallback: a template the portfolio does not hold has no row and no rating
            if len(have) != n:
                raise ValueError(f"{judge} gave {len(have)} ratings to template {t} of {model}, run {run}, which holds {n}")
            fill = [min(have) if have else lowest] * (PARTS - n)
            units.setdefault(model, {}).setdefault((int(run), t), []).extend(have + fill)
    rng = np.random.default_rng(SCORE_SEED)
    rows = {}
    for m, u in units.items():
        vals = [u[k] for k in sorted(u)]
        boot = []
        for _ in range(SCORE_RESAMPLES):
            flat = [x for i in rng.integers(0, len(vals), len(vals)) for x in vals[i]]
            boot.append(sum(flat) / len(flat))
        rows[m] = (st.mean(x for v in vals for x in v), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)))
    anchor = [r["model"] for r in roster if r["role"].startswith("anchor")][0]
    rows[anchor] = (7.0, 7.0, 7.0)                 # the anchor's portfolio counts as a seven
    return rows


def leaderboard(rows, roster):
    role = {r["model"]: r["role"] for r in roster}
    lines = ["| Rank | Model | Council | Score [95% CI] |", "|---|---|:--:|---:|"]
    shown = {m: float(f"{rows[m][0]:.2f}") for m in rows}                # the score as printed
    # models with the same printed score share a rank, the narrower interval first
    for m in sorted(rows, key=lambda m: (-shown[m], rows[m][2] - rows[m][1])):
        s, lo, hi = rows[m]
        i = 1 + sum(x > shown[m] for x in shown.values())
        lines.append(f"| {i} | {m} | {role.get(m) or '—'} | {s:.2f} [{lo:.2f}, {hi:.2f}] |")
    return "\n".join(lines)


def _pearson(x, y):
    xc, yc = x - x.mean(-1, keepdims=True), y - y.mean(-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (xc * yc).sum(-1) / np.sqrt((xc ** 2).sum(-1) * (yc ** 2).sum(-1))


def _spearman(x, y):
    return _pearson(rankdata(x, axis=-1), rankdata(y, axis=-1))


def _interval(v):
    v = v[np.isfinite(v)]
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def correlation(x, y):
    """Pearson r and Spearman rho with 95% intervals from resampling the models."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    i = np.random.default_rng(CORR_SEED).integers(0, len(x), (CORR_RESAMPLES, len(x)))
    return {"n": len(x), "r": float(_pearson(x, y)), "r_ci": _interval(_pearson(x[i], y[i])),
            "rho": float(_spearman(x, y)), "rho_ci": _interval(_spearman(x[i], y[i]))}


def public_values(benchmarks, releases):
    vals = {}                                      # benchmark -> model -> value, in file order
    for b in benchmarks:
        vals.setdefault(b["benchmark"], {})[b["model"]] = float(b["value"])
    month = lambda d: (int(d[:4]) - 2024) * 12 + int(d[5:7]) - 1  # noqa: E731  (months since January 2024)
    vals["Release month"] = {r["model"]: month(r["release_date"]) for r in releases}
    return vals


def benchmark_table(rows, vals):
    corr = {b: correlation([rows[m][0] for m in v], list(v.values())) for b, v in vals.items()}
    lines = ["| Benchmark | Models | Pearson r [95% CI] | Spearman ρ [95% CI] |", "|---|---:|---:|---:|"]
    for b in sorted(BOARDS + ["Release month"], key=lambda b: -corr[b]["r"]):    # the highest Pearson r at the top
        c = corr[b]
        lines.append(f"| {b} | {c['n']} | {c['r']:.2f} [{c['r_ci'][0]:.2f}, {c['r_ci'][1]:.2f}] | "
                     f"{c['rho']:.2f} [{c['rho_ci'][0]:.2f}, {c['rho_ci'][1]:.2f}] |")
    return "\n".join(lines), corr


def common_ability(vals, pool):
    """One common ability per model from the benchmarks in `pool`: each benchmark standardized over the models it lists,
    then the first principal component of the table fitted to the values listed (Ruan et al., 2024): each benchmark its
    own offset and scale, each model one ability, fitted by turns until nothing changes. Only models with values on three
    of the benchmarks or more get a common ability."""
    n = {}
    for b in pool:
        for m in vals[b]:
            n[m] = n.get(m, 0) + 1
    ms = sorted(m for m in n if n[m] >= MIN_VALUES)
    Z = np.full((len(ms), len(pool)), np.nan)
    for j, b in enumerate(pool):
        v = np.array(list(vals[b].values()))
        for i, m in enumerate(ms):
            if m in vals[b]:
                Z[i, j] = (vals[b][m] - v.mean()) / v.std()
    seen = ~np.isnan(Z)
    start = th = np.nanmean(Z, axis=1)                 # start from the average of the standardized values
    th = (th - th.mean()) / th.std()
    for _ in range(10_000):
        a, s = np.empty(len(pool)), np.empty(len(pool))
        for j in range(len(pool)):
            s[j], a[j] = np.polyfit(th[seen[:, j]], Z[seen[:, j], j], 1)
        new = np.nansum(s * (Z - a), axis=1) / (seen * s ** 2).sum(axis=1)
        new = (new - new.mean()) / new.std()
        done = np.abs(new - th).max() < 1e-12
        th = new
        if done:
            break
    else:
        raise RuntimeError("the common ability did not settle")
    assert _pearson(th, start) > 0                     # the ability runs the same way as the benchmarks
    return dict(zip(ms, th))


def pooled_table(rows, vals):
    """Every benchmark against the common ability of the other benchmarks; the game and the release month against the
    common ability of all seven, never part of it."""
    game = {m: rows[m][0] for m in rows}
    corr = {}
    for name in BOARDS + [GAME_ROW, "Release month"]:
        ability = common_ability(vals, [b for b in BOARDS if b != name])
        x = game if name == GAME_ROW else vals[name]
        keys = [m for m in ability if m in x]
        corr[name] = correlation([x[m] for m in keys], [ability[m] for m in keys])
    lines = ["| Measure | Models | Pearson r [95% CI] | Spearman ρ [95% CI] |", "|---|---:|---:|---:|"]
    for b in sorted(corr, key=lambda b: -corr[b]["r"]):                         # the highest Pearson r at the top
        c = corr[b]
        lines.append(f"| {'**' + b + '**' if b == GAME_ROW else b} | {c['n']} | {c['r']:.2f} [{c['r_ci'][0]:.2f}, {c['r_ci'][1]:.2f}] | "
                     f"{c['rho']:.2f} [{c['rho_ci'][0]:.2f}, {c['rho_ci'][1]:.2f}] |")
    return "\n".join(lines)


def agreement(ratings, roster):
    """How far the judges agree, from the ratings alone: two halves of the council with no judge in common,
    one judge per company in each, scoring the models by themselves; two judges on the parallel contexts both rated, within
    one model's portfolios and across all; Krippendorff's alpha; and how often a low rating is shared."""
    company = {r["model"]: r["company"] for r in roster}
    judges = sorted({r["judge"] for r in ratings})
    text = {}                                      # (run, model, template, parallel context) -> judge -> rating
    for r in ratings:
        text.setdefault((r["run"], r["model"], r["template"], r["parallel_context"]), {})[r["judge"]] = number(r["rating"])
    across, within, shared, base = [], [], [], []
    for a, b in itertools.combinations(judges, 2):
        keys = [k for k, v in text.items() if a in v and b in v]
        x, y = np.array([text[k][a] for k in keys], float), np.array([text[k][b] for k in keys], float)
        across.append(float(_pearson(x, y)))
        per = []
        for m in sorted({k[1] for k in keys}):
            i = np.array([k[1] == m for k in keys])
            if i.sum() > 10 and x[i].std() > 0 and y[i].std() > 0:
                per.append(float(_pearson(x[i], y[i])))
        within.append(float(np.mean(per)))
        for u, v in ((x, y), (y, x)):              # one judge rates it low: how often does the other?
            if (u <= LOW).sum() >= 10:
                shared.append(float((v[u <= LOW] <= LOW).mean()))
                base.append(float((v <= LOW).mean()))
    vals = [np.array(list(v.values()), float) for v in text.values() if len(v) >= 2]
    allv = np.concatenate(vals)
    n = len(allv)
    observed = sum(((v[:, None] - v[None, :]) ** 2).sum() / (len(v) - 1) for v in vals) / n
    alpha = 1 - observed / (2 * allv.var() * n / (n - 1))   # Krippendorff's alpha, interval metric
    by = {}
    for j in judges:
        by.setdefault(company[j], []).append(j)
    halves = []
    for pick in itertools.product(*[by[c] for c in sorted(by)]):
        h1 = set(pick)
        if min(h1) > min(set(judges) - h1):
            continue                               # each split once
        s = ({}, {})
        for r in ratings:
            s[r["judge"] not in h1].setdefault(r["model"], []).append(number(r["rating"]))
        ms = [m for m in s[0] if m in s[1]]
        x, y = np.array([st.mean(s[0][m]) for m in ms]), np.array([st.mean(s[1][m]) for m in ms])
        halves.append((float(_pearson(x, y)), float(_spearman(x, y))))
    r_, rho = [h[0] for h in halves], [h[1] for h in halves]
    return {"halves": float(np.mean(r_)), "within": float(np.mean(within)), "across": float(np.mean(across)), "alpha": alpha,
            "shared": float(np.mean(shared)), "base": float(np.mean(base))}

def councils(ratings, roster, templates):
    """One company's two judges as the whole council: the leaderboard each company's judges give by themselves, scored as
    the paper scores (`scores`), against each other company's and against the other four judges', over the rated models."""
    company = {r["model"]: r["company"] for r in roster}
    anchor = [r["model"] for r in roster if r["role"].startswith("anchor")][0]
    companies = sorted({company[r["judge"]] for r in ratings})

    def board(keep):
        rows = scores([r for r in ratings if keep(company[r["judge"]])], roster, templates)
        rows.pop(anchor)                           # the anchor is not rated
        return rows

    alone = {c: board(lambda k, c=c: k == c) for c in companies}
    rest = {c: board(lambda k, c=c: k != c) for c in companies}
    pairs = [(alone[a], alone[b]) for a, b in itertools.combinations(companies, 2)]
    others = [(alone[c], rest[c]) for c in companies]
    r = lambda x, y: correlation([x[m][0] for m in sorted(set(x) & set(y))], [y[m][0] for m in sorted(set(x) & set(y))])["r"]   # noqa: E731
    return [r(x, y) for x, y in pairs], [r(x, y) for x, y in others]


def council_table(ratings, roster, templates):
    """Does the choice of judges matter? Three questions, each with the tests that answer it."""
    a = agreement(ratings, roster)
    pairs, others = councils(ratings, roster, templates)
    span = lambda v: f"{min(v):.2f}" if f"{min(v):.2f}" == f"{max(v):.2f}" else f"{min(v):.2f}–{max(v):.2f}"   # noqa: E731
    return "\n".join([
        "| Test | Result |", "|---|---|",
        "| ***Does the leaderboard depend on which judges rate?*** **No.** | |",
        f"| Two halves of the council, no judge in common | same order, r {a['halves']:.2f} |",
        f"| One company's two judges alone, against another company's | same order, r {span(pairs)} |",
        f"| One company's two judges alone, against the other four | same order, r {span(others)} |",
        "| ***Do the judges check the sentences, not the model's reputation?*** **Yes.** | |",
        f"| Two judges on the parallel contexts of one model | agree on which are weaker, r {a['within']:.2f} |",
        f"| One judge rates a parallel context {LOW} or lower | another does too in {a['shared']:.0%} of cases ({a['base']:.0%} for any parallel context) |",
        "| ***How much does a single rating vary?*** **As much as with any raters.** | |",
        f"| Two judges on the same parallel context | r {a['across']:.2f} |",
        f"| All judges on all parallel contexts | Krippendorff's α {a['alpha']:.2f} |"])


def uncertainty(ratings, roster, templates):
    """Where a score's uncertainty comes from: each model's ratings as context templates (the 15 of three runs) by judges,
    after taking out each judge's general strictness, split into the templates, the judges' leaning on that model, and the
    noise of single ratings; the median share over the models, with a 95% interval from resampling the models."""
    company = {r["model"]: r["company"] for r in roster}
    judges = sorted({r["judge"] for r in ratings})
    size = {(t["run"], t["model"], int(t["template"])): int(t["parallel_contexts"]) for t in templates}
    given = {}
    for r in ratings:
        given.setdefault((r["run"], r["judge"], r["model"]), {}).setdefault(int(r["template"]), []).append(number(r["rating"]))
    cells = {}                                     # model -> (run, template) -> judge's mean rating, missing parts filled as in `scores`
    for (run, judge, model), g in given.items():
        lowest = min(x for v in g.values() for x in v)
        for t in range(1, PARTS + 1):
            have, n = g.get(t, []), size.get((run, model, t), 0)   # not-a-fallback: a template the portfolio does not hold has no row and no rating
            cells.setdefault(model, {}).setdefault((int(run), t), {})[judge] = st.mean(have + [min(have) if have else lowest] * (PARTS - n))
    table = {m: np.array([[u[k].get(j, np.nan) for j in judges] for k in sorted(u)])   # not-a-fallback: a judge never rates its own model; that column is dropped below
             for m, u in cells.items()}
    dev = {j: [] for j in judges}                  # a judge's deviation from the other judges on the same template
    for a in table.values():
        mu = np.nanmean(a, 1)
        for i, j in enumerate(judges):
            dev[j].extend((a[:, i] - mu)[~np.isnan(a[:, i])])
    strict = np.array([np.mean(dev[j]) for j in judges])
    shares = []
    for m, a in table.items():
        a = (a - strict)[:, ~np.isnan(a).any(0)]     # the judges who rated every template of the model
        nt, nj = a.shape
        g, t, j = a.mean(), a.mean(1) - a.mean(), a.mean(0) - a.mean()
        e = a - g - t[:, None] - j[None, :]
        noise = (e ** 2).sum() / ((nt - 1) * (nj - 1))
        parts = np.array([max(nj * (t ** 2).sum() / (nt - 1) - noise, 0) / nj / nt,
                          max(nt * (j ** 2).sum() / (nj - 1) - noise, 0) / nt / nj, noise / (nt * nj)])
        shares.append(parts / parts.sum())
    shares = np.array(shares)
    rng = np.random.default_rng(SHARE_SEED)
    boot = np.array([np.median(shares[rng.integers(0, len(shares), len(shares))], 0) for _ in range(SHARE_RESAMPLES)])
    return {name: (float(np.median(shares[:, k])), float(np.percentile(boot[:, k], 2.5)), float(np.percentile(boot[:, k], 97.5)))
            for k, name in enumerate(["templates", "judges", "single ratings"])}

def own_company(ratings, roster):
    """Does a company's council pair rate the company's own models higher? Each judge's average rating of a portfolio
    against the average of the judges from outside the model's company (at least two), fitted on that average as the
    portfolio's quality; the difference left on the company's own portfolios, averaged over the company's two judges, in
    rating points. A second fit lets the difference change with quality and reads it at the company's weakest and strongest
    portfolio. The 95% intervals resample whole models, the company's and the others' apart, since a model's three
    portfolios are not independent; a company whose judges rate fewer than three of its models is not reported."""
    company = {r["model"]: r["company"] for r in roster}
    cell = {}                                      # (run, model) -> judge -> ratings, in file order
    for r in ratings:
        cell.setdefault((r["run"], r["model"]), {}).setdefault(r["judge"], []).append(number(r["rating"]))
    by = {k: {j: st.mean(v) for j, v in d.items()} for k, d in cell.items()}
    judges = sorted({r["judge"] for r in ratings})
    rng = np.random.default_rng(OWN_SEED)
    found = {}
    for c in sorted({company[j] for j in judges}):
        rows = {}                                  # judge -> (model, quality, difference from the outside judges)
        for j in [j for j in judges if company[j] == c]:
            rows[j] = []
            for (run, m), js in by.items():
                out = [w for i, w in js.items() if company[i] != c]
                if j in js and len(out) >= 2:
                    rows[j].append((m, st.mean(out), js[j] - st.mean(out)))
        models = sorted({r[0] for v in rows.values() for r in v})
        mine, others = [m for m in models if company[m] == c], [m for m in models if company[m] != c]
        if len(mine) < 3:
            continue

        def fit(ms):
            flat, ends = [], []
            for v in rows.values():
                sel = [r for m in ms for r in v if r[0] == m]
                q, d = np.array([r[1] for r in sel]), np.array([r[2] for r in sel])
                own = np.array([company[r[0]] == c for r in sel], float)
                if own.sum() == 0:
                    continue
                qc = q - q.mean()
                flat.append(np.linalg.lstsq(np.column_stack([np.ones(len(q)), qc, own]), d, rcond=None)[0][2])
                b = np.linalg.lstsq(np.column_stack([np.ones(len(q)), qc, own, own * qc]), d, rcond=None)[0]
                ends.append([b[2] + b[3] * (q[own == 1].min() - q.mean()), b[2] + b[3] * (q[own == 1].max() - q.mean())])
            return [float(np.mean(flat))] + [float(x) for x in np.mean(ends, axis=0)]

        point = fit(mine + others)
        boot = np.array([fit(list(rng.choice(mine, len(mine))) + list(rng.choice(others, len(others))))
                         for _ in range(OWN_RESAMPLES)])
        found[c] = [(point[k], float(np.percentile(boot[:, k], 2.5)), float(np.percentile(boot[:, k], 97.5))) for k in range(3)]
    return found

def own_company_figure(full, without, roster, path):
    """The top ten of the leaderboard side by side, in the order of the full leaderboard: scored by all judges, and by the
    judges outside each model's company; horizontal bars with 95% intervals, which resample the model's context templates.
    The anchor counts as a seven in both and has no interval."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    BLUE, INK, INK2, GRID = "#2a78d6", "#0b0b0b", "#52514e", "#e4e3df"
    anchor = [r["model"] for r in roster if r["role"].startswith("anchor")][0]
    top = sorted(full, key=lambda m: -full[m][0])[:10]
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 3.0), dpi=200, sharex=True, sharey=True)
    for ax, rows, title in ((axes[0], full, "All judges"), (axes[1], without, "Without its own company's judges")):
        for y, m in enumerate(top):
            ax.barh(y, rows[m][0], height=0.6, color=BLUE, linewidth=0)
            if m == anchor:
                continue                           # the anchor is not rated: no interval
            ax.plot(rows[m][1:], [y, y], color=INK, linewidth=0.9)
            for x in rows[m][1:]:
                ax.plot([x, x], [y - 0.15, y + 0.15], color=INK, linewidth=0.9)
        ax.set_title(title, fontsize=8, color=INK)
        ax.set_xlim(5.5, 7.5)
        ax.tick_params(axis="x", labelsize=7, colors=INK2, length=0)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
    axes[0].set_yticks(range(len(top)), [f"{m} (anchor)" if m == anchor else m for m in top], fontsize=7, color=INK)
    axes[0].invert_yaxis()
    fig.supxlabel("score (the axis starts at 5.5)", fontsize=7, color=INK)
    fig.tight_layout()
    fig.savefig(path, metadata={"Software": None})
    plt.close(fig)

def roster_table(roster):
    lines = ["| Model | Company | Served by | Model id |", "|---|---|---|---|"]
    for r in sorted(roster, key=lambda r: (r["company"], r["model"])):
        lines.append(f"| {r['model']} | {r['company']} | {r['served_by']} | `{r['model_id']}` |")
    return "\n".join(lines)


def figure(rows, vals, corr, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    BLUE, INK, INK2, GRID, BAR = "#2a78d6", "#0b0b0b", "#52514e", "#e4e3df", "#6aa0e2"   # BAR: the dots' blue, a third of the way to white
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    fig, axes = plt.subplots(2, 3, figsize=(5.5, 4.6), sharey=True)
    for ax, b in zip(axes.flat, PANELS):
        ms = list(vals[b])
        y = np.array([rows[m][0] for m in ms]); x = np.array([vals[b][m] for m in ms])
        err = np.array([[rows[m][0] - rows[m][1] for m in ms], [rows[m][2] - rows[m][0] for m in ms]])
        ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        a, c0 = np.polyfit(x, y, 1); xs = np.array([x.min(), x.max()]); ax.plot(xs, a * xs + c0, color=INK2, lw=1, zorder=1)
        ax.errorbar(x, y, yerr=err, fmt="none", ecolor=BAR, elinewidth=1.3, capsize=0, zorder=2)
        ax.scatter(x, y, s=16, color=BLUE, edgecolor="white", linewidth=0.6, zorder=3)
        ax.set_title(b, fontsize=8.5, color=INK, loc="left", pad=14)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
        ax.text(0, 1.015, f"r {corr[b]['r']:.2f}   ρ {corr[b]['rho']:.2f}   n {corr[b]['n']}", transform=ax.transAxes, fontsize=8, color=INK2, va="bottom")
        ax.set_ylim(2.2, 7.6)
    for ax in axes[:, 0]:
        ax.set_ylabel("score in the game")
    h1 = plt.Line2D([], [], ls="", marker="o", ms=5, color=BLUE, markeredgecolor="white", label="model")
    h2 = plt.Line2D([], [], color=INK2, lw=1, label="straight-line fit")
    h3 = plt.Line2D([], [], color=BAR, lw=1.3, label="95% interval of the score")
    fig.legend(handles=[h1, h2, h3], loc="lower center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Metanym Game score against six public benchmarks", x=0.01, ha="left", fontsize=10, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=300, facecolor="white", metadata={"Software": None})


def main():
    ratings, roster, templates = read("ratings.csv"), read("roster.csv"), read("templates.csv")
    rows = scores(ratings, roster, templates)
    vals = public_values(read("benchmarks.csv"), read("releases.csv"))
    bench, corr = benchmark_table(rows, vals)
    tables = "\n\n".join([f"### leaderboard\n\n{leaderboard(rows, roster)}", f"### benchmarks\n\n{bench}",
                          f"### pooled\n\n{pooled_table(rows, vals)}",
                          f"### roster\n\n{roster_table(roster)}",
                          f"### council\n\n{council_table(ratings, roster, templates)}"]) + "\n"
    OUT.mkdir(exist_ok=True)
    (OUT / "tables.md").write_text(tables)
    figure(rows, vals, corr, OUT / "benchmark_correlations.png")
    company = {r["model"]: r["company"] for r in roster}
    without = scores([r for r in ratings if company[r["judge"]] != company[r["model"]]], roster, templates)
    own_company_figure(rows, without, roster, OUT / "own_company.png")
    place = lambda board: {m: k + 1 for k, m in enumerate(sorted(board, key=lambda m: -board[m][0]))}   # noqa: E731
    before, after = place(rows), place(without)
    move = max(abs(without[m][0] - rows[m][0]) for m in rows)
    by = {}                                        # (run, model) -> judge -> average rating
    for r in ratings:
        by.setdefault((r["run"], r["model"]), {}).setdefault(r["judge"], []).append(number(r["rating"]))
    for j in sorted({r["judge"] for r in ratings}):
        gap = {}                                   # model -> the judge's rating less the outside judges', per run
        for (run, m), js in by.items():
            out = [st.mean(v) for i, v in js.items() if company[i] != company[j]]
            if j in js and len(out) >= 2:
                gap.setdefault(m, []).append(st.mean(js[j]) - st.mean(out))
        base = st.mean(x for m, v in gap.items() if company[m] != company[j] for x in v)
        fav = max((m for m in gap if company[m] == company[j]), key=lambda m: st.mean(gap[m]))
        print(f"{j}: {base:+.2f} against the outside judges on other companies' models; most on {fav}, by "
              + ", ".join(f"{x:+.2f}" for x in gap[fav]) + " in the three runs")
    print(f"Without its own company's judges no model moves by more than {move:.2f}; " + "; ".join(
        f"{m} {before[m]} -> {after[m]}" for m in sorted(rows, key=lambda m: before[m])[:10]))
    print("A score's uncertainty comes from " + ", ".join(f"{k} {v[0]:.0%} [{v[1]:.0%}, {v[2]:.0%}]"
                                                         for k, v in uncertainty(ratings, roster, templates).items()))
    show = lambda x: f"{x[0]:+.2f} [{x[1]:+.2f}, {x[2]:+.2f}]"   # noqa: E731
    for c, (mean, weakest, strongest) in own_company(ratings, roster).items():
        print(f"{c}'s judges rate {c}'s models higher by {show(mean)} rating points; at its weakest portfolio "
              f"{show(weakest)}, at its strongest {show(strongest)}")
    reasoning = sum(1 for p in read("portfolios.csv") if p["reasoning_tokens"] not in ("", "0"))
    print(f"{len(ratings)} ratings, {len(rows)} rows on the leaderboard; portfolios whose reply reports reasoning tokens: {reasoning}")
    print(f"{len(templates)} context templates; the average has {st.mean(int(t['words']) for t in templates):.1f} words "
          f"and {st.mean(int(t['slots']) for t in templates):.1f} slots")
    expected = (HERE / "expected/tables.md").read_text()
    if tables != expected:
        import difflib
        sys.stdout.writelines(difflib.unified_diff(expected.splitlines(True), tables.splitlines(True), "expected/tables.md", "out/tables.md"))
        sys.exit("The tables differ from the paper.")
    print("Every table matches the paper. Written: out/tables.md, out/benchmark_correlations.png, out/own_company.png")


if __name__ == "__main__":
    main()
