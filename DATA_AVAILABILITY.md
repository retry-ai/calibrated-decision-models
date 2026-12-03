# Data availability

The public release is designed to let a reader check every number in the paper and score their own model on the frozen benchmark, without publishing anything derived from identifiable register records.

The immutable public snapshot corresponding to release **v1.0.0** is archived on Zenodo at **https://doi.org/10.5281/zenodo.24789721**. The repository-wide concept DOI is `10.5281/zenodo.24789720`.
The accompanying paper preprint is archived separately on Zenodo at **https://doi.org/10.5281/zenodo.24789810**.

## Included

- `data/benchmark/v1/` — the frozen held-out split of the first dataset (959 records) and its third-family paraphrase, with hashes in `manifest.json`
- `data/benchmark/v2/` — the frozen held-out split of the ambiguity-heavy dataset (504 records) and its paraphrase
- `data/stats/` — evaluation reports for every model and variant the paper cites, plus frame, world, scenario, audit and export statistics
- `data/manifests/` — one manifest per pipeline stage and dataset: sources, snapshot dates, model names, counts and hashes
- the full pipeline, training, evaluation, harness and serving code
- the paper template, the rendered manuscript and the PDF

Benchmark records carry a scenario id, an opaque organization id (`org-NNN`), a two-digit industry class, the construction class, the rendered prompt, the options, the target distribution and the auditor's verdict. They contain no organization names or business identifiers: the world sampler never reads names or identifiers out of register records, and generated organizations are fictional.

## Not included

- `data/raw/` — the register pull and the verbatim generation logs. Register records contain company names, and small-company names often embed natural persons' names.
- `data/worlds/`, `data/scenarios/`, `data/training/` — organization worlds, the full scenario sets and the training exports. They are regenerable with the scripts; regenerated text will differ in wording, which is why the held-out splits are frozen.
- model weights and LoRA adapters

## What this supports

`node scripts/render-paper.mjs` re-renders the manuscript strictly from `data/stats/` and `data/manifests/` and fails on any missing number. `python -m bench verify` checks a frozen benchmark against its manifest, and `python -m bench score` scores any model on it with the paper's metrics. Retraining the students requires regenerating the training data or training on your own data in the same record format.

The benchmark, statistics and manifests are licensed under CC BY 4.0.
