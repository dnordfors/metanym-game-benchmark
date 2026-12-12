# The Metanym Game: data and code for the tables

The files here rebuild the paper's tables and its benchmark figure, and check the tables against the paper.

## Run

```
bash reproduce.sh
```

It needs Python 3.10 with numpy, scipy and matplotlib (`environment.yml`), makes no calls to any model, and takes a
few seconds. It writes `out/tables.md`, `out/benchmark_correlations.png` and `out/own_company.png`, prints the size of
the average context template, the numbers behind the paper's section 5 and the anchoring numbers of its section 3, and ends with "Every table matches the paper."

## Files

- `data/ratings.csv`: every factual rating the council gave in the three runs to a part the rated portfolio holds, one row each: the run, the judge, the
  model whose portfolio was rated, the context template's number in its portfolio (1–5), the parallel context (1–5) and the rating as the judge wrote
  it. A council member never rates its own portfolio. DeepSeek V4 Pro's ratings of Qwen3 30B's portfolio in run 2 are missing;
  that portfolio is averaged over the other five judges. The anchor, GPT-5.5's portfolio, counts as a seven and has no
  ratings.
- `data/portfolios.csv`: every portfolio of the three runs, with the reasoning tokens the vendor reported (empty where
  the vendor reports none).
- `data/templates.csv`: the size of the context templates, one row for each of the first five templates of every
  portfolio of the three runs: the run, the model, the template's number in its portfolio, its words and its slots. A
  slot is a name in square brackets in the template; a name that appears twice counts once. The parallel contexts are
  the metanym sets of the template's table, at most five. Four portfolios hold four templates, and the templates of
  Llama 3.1 8B hold three parallel contexts each. A part a portfolio does not hold counts at the lowest rating the same
  judge gave the parts it holds: a parallel context at the lowest of its context template, a context template at the
  lowest of the portfolio (`scripts/reproduce.py`, `scores`).
- `data/benchmarks.csv`: each model's public value on each benchmark of the benchmark table, with the listing it was
  read from, the source, the address and the date it was read.
- `data/releases.csv`: each model's release date, with its source. The anchor, GPT-5.5, counts as a seven and enters no
  correlation, so it has no row here or in `data/benchmarks.csv`.
- `data/roster.csv`: each model with its company, the service it was played through, its model id, and its role on
  the council.
- `data/anchoring.csv`: the factual ratings of a separate run of the metanym game behind the paper's section 3 on the
  anchor, one row per parallel context: whether the judge rated without an anchor (`none`) or against one
  (`anchored`), the judge, the model whose portfolio was rated, the context template, the parallel context and the
  rating. In that run twelve models each rated all twelve portfolios, with a rubric prompt and a roster of its own;
  the anchor was Claude Opus 4.5's portfolio, counted as a seven. Three anchored replies could not be read and have no
  rows.
- `expected/tables.md`: the tables as printed in the paper.
- `scripts/reproduce.py`: the computation.
- `SHA256SUMS`: the checksum of every file.

The intervals are drawn from seeded resamples in the order of the rows of `data/ratings.csv` and
`data/benchmarks.csv`; in that order they come out exactly as printed.

## Licence

The code is under the MIT License, the data and texts under CC BY 4.0 (`LICENSE`).
