# Calibrated small decision models: pipeline, benchmark and paper

Reproducibility artifacts for the preprint *Distribution-Target Supervision
for Calibrated Small Decision Models* (Mika Sipilä, 2026; PDF in `paper/`,
preprint at https://doi.org/10.5281/zenodo.24789810).

The repository holds a research pipeline that builds synthetic
decision-training data grounded in the Finnish business register, distils a
small decision model against designed target distributions, and renders the
paper **from pipeline outputs**: the build fails if the paper cites a number
the pipeline did not produce.

What is here:

- `scripts/` — the data pipeline (plain Node ≥ 20, no dependencies)
- `train/` — training and evaluation (Python, PyTorch)
- `bench/` — a stdlib-only harness that scores any model on the frozen benchmark
- `serve/` — an HTTP sidecar that serves an exported student
- `data/benchmark/` — the frozen benchmarks v1 and v2 with hashes
- `data/stats/`, `data/manifests/` — every number the paper cites
- `paper/` — the template, the rendered Markdown and the PDF

Release v1.0.0 is archived on Zenodo: https://doi.org/10.5281/zenodo.24789721.

See `DATA_AVAILABILITY.md` for what is and is not included, and
`LICENSING.md` for licenses.

## Reproduce the paper's numbers

```bash
node scripts/render-paper.mjs           # strict: fails on any number missing from data/
python -m bench verify --benchmark data/benchmark/v1
```

## Pipeline

| Stage | Script | Output |
| --- | --- | --- |
| 00 | `scripts/00-pull-prh.mjs` | Raw register shards (`data/raw/prh/`), resumable, ~826k companies |
| 00b | `scripts/00b-pull-tol.mjs` | TOL 2008/2025 code lists + 2002→2008→2025 correspondence maps (`data/raw/tol/`) |
| 01 | `scripts/01-frame-stats.mjs` | Sampling-frame statistics (`data/stats/frame.json`) |
| 02 | `scripts/02-sample-worlds.mjs` | Org worlds: stratified TOL sample, fictional identities, identity-free by construction (`data/worlds/<dataset>-orgs.jsonl`) |
| 03 | `scripts/03-enrich-worlds.mjs` | LLM world enrichment: agents, capability roster, connections per org; resumable; every request/response logged to `data/raw/gen/` (`data/worlds/<dataset>-orgs.enriched.jsonl`) |
| 04 | `scripts/04-gen-scenarios.mjs` | Decision scenarios with labels by construction (clear / ambiguous / out_of_scope / underspecified → choose or defer); self-contained versioned records; `--mix` sets the per-org class counts (`data/scenarios/<dataset>-scenarios.jsonl`) |
| 04b | `scripts/04b-paraphrase.mjs` | Paraphrase a split with a third model family (E8 recipe-vs-decision gate); same leakage validators plus a minimum-rewrite check (`data/training/soft.<dataset>.<split>.para.jsonl`) |
| 05 | `scripts/05-audit-scenarios.mjs` | Teacher audit: independent model takes each scenario cold, verdict vs construction label; agreement per class is the dataset quality score, disagreements land in a triage file (`data/scenarios/<dataset>-audited.jsonl`) |
| 06 | `scripts/06-export-training.mjs` | Training export: SFT pairs + soft option-distribution targets from construction classes; broken clear cases (auditor-rejected) dropped; org-level 80/10/10 splits. E2: `--holdout-classes auto:N` (or a list) sends every organization of those TOL classes to a fourth `unseen` split; `--tag e2` writes `soft.<dataset>-e2.*` so the canonical export is never overwritten (`data/training/`) |
| 07 | `train/` (Python) | LoRA/QLoRA distillation with KL loss on option-letter logits against construction targets; `eval_calibration.py` produces E1 (per-class confidence, ECE, temperature scaling, ladder check) |
| bench | `scripts/freeze-benchmark.mjs` | Freeze a test split and its paraphrase as an immutable benchmark version with hashes (`data/benchmark/vN/`); `eval_calibration.py --benchmark` scores all three variants |
| harness | `bench/` (Python, stdlib only) | Public benchmark harness: verify a frozen version, render rows as the student sees them, score any adapter (`uniform`, `http`, `python`, the lab's own heads) with the evaluator's metrics, markdown report; `python -m bench --help` |
| paper | `scripts/render-paper.mjs` | `paper/paper.md` from `paper/paper.template.md` |

```bash
npm run dev:all         # fast iteration loop: ~1k companies from 10 seeded
                        # random pages (seconds), stats, draft paper
npm run pull            # full register pull (~8.3k requests; resumable)
npm run stats
npm run paper           # strict: fails on any unresolved {{stat:…}}
npm run paper:draft     # renders with ⟨MISSING …⟩ markers
npm run all
```

Iterate against the `dev` dataset: the pull is seeded (`--seed`) so runs are
comparable, and pages are scattered across the register because page order
follows business-id age — consecutive pages would all be 1970s companies.
Expensive stages (org sampling, generation, teacher passes) take their own
caps (e.g. `--orgs 50` on the stage-02 sampler) — that is where iteration
cost actually lives; raw pulls are cheap.

Stage 03 (LLM enrichment) is not part of `dev:all` because it needs a model.
Point it at any OpenAI-compatible endpoint, e.g. a local server:

```bash
node scripts/03-enrich-worlds.mjs --dataset dev \
  --endpoint http://localhost:11434/v1 --model <your-local-model>
node scripts/03-enrich-worlds.mjs --dataset dev --dry-run   # no-LLM plumbing test
```

It is resumable (already-enriched orgs are skipped; re-run to retry
failures), validates every generation against the enrichment schema with
error-fed retries, and logs each request/response under `data/raw/gen/` so
generation reliability is auditable and citable.

Raw pulls, worlds, scenarios and training exports are regenerable and are
not committed; the frozen benchmarks, statistics and manifests are.

## Reproducibility contract

- Every stage writes a manifest (`data/manifests/`) with source, license,
  snapshot date, and per-shard hashes.
- The paper template references numbers only as `{{stat:…}}`/`{{manifest:…}}`
  placeholders; strict rendering makes uncited-by-pipeline claims impossible.
- From-zero reproduction is bounded by two pinned externalities: the registry
  snapshot date and teacher model versions (recorded in manifests).

## Data sources and licenses

- **PRH / Finnish Business Information System open data**
  (avoindata.prh.fi) — CC BY 4.0, attribution: Finnish Patent and
  Registration Office (PRH). No PRH/YTJ logos anywhere in this project.
- **Statistics Finland classification API** (data.stat.fi) — CC BY 4.0,
  attribution: Statistics Finland.

Small-company names often embed natural persons' names. Register identities
(names, business IDs) are used only inside the local pipeline as sampling
frame and conditioning text; **released datasets and models must never
contain them** — generated org worlds always carry fictional identities.

