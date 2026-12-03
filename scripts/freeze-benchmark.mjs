#!/usr/bin/env node
/**
 * Freeze a dataset's held-out test split as an immutable benchmark version.
 *
 * Copies the original test rows and their paraphrased variant into
 * data/benchmark/<version>/ with a manifest of hashes, counts per class,
 * the shuffle seed the shuffled variant is defined by (it is a runtime
 * permutation of the original rows, never a file), and the paraphraser.
 * Refuses to overwrite an existing version unless --force. Models are
 * then scored on a frozen version (eval_calibration.py --benchmark) so a
 * later regeneration cannot be mistaken for a training improvement.
 *
 *   node scripts/freeze-benchmark.mjs --dataset full --version v1 [--shuffle-seed 7]
 */
import { readFileSync, writeFileSync, mkdirSync, existsSync, copyFileSync, rmSync } from "node:fs";
import { createHash } from "node:crypto";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const LAB = join(dirname(fileURLToPath(import.meta.url)), "..");
const args = process.argv.slice(2);
function flag(name, fallback) {
  const i = args.indexOf(`--${name}`);
  return i >= 0 ? args[i + 1] : fallback;
}
const dataset = flag("dataset", "full");
const version = flag("version", "");
const shuffleSeed = Number(flag("shuffle-seed", 7));
const force = args.includes("--force");
if (!/^v\d+$/.test(version)) {
  console.error("Use --version vN (e.g. v1)");
  process.exit(1);
}

const src = {
  original: join(LAB, "data", "training", `soft.${dataset}.test.jsonl`),
  paraphrased: join(LAB, "data", "training", `soft.${dataset}.test.para.jsonl`),
};
for (const [name, p] of Object.entries(src)) {
  if (!existsSync(p)) {
    console.error(`Missing ${name} split: ${p}`);
    process.exit(1);
  }
}
const dir = join(LAB, "data", "benchmark", version);
if (existsSync(dir) && !force) {
  console.error(`${dir} exists — a frozen benchmark is never overwritten (use --force only to redo a mistake)`);
  process.exit(1);
}
if (existsSync(dir)) rmSync(dir, { recursive: true });
mkdirSync(dir, { recursive: true });

const sha = (p) => createHash("sha256").update(readFileSync(p)).digest("hex");
const rows = (p) => readFileSync(p, "utf8").trim().split("\n").filter(Boolean).map((l) => JSON.parse(l));
const original = rows(src.original);
const para = rows(src.paraphrased);
const ids = new Set(original.map((r) => r.scenarioId));
const missing = original.filter((r) => !para.some((p) => p.scenarioId === r.scenarioId)).length;
if (para.length !== original.length || missing > 0 || para.some((p) => !ids.has(p.scenarioId))) {
  console.error(`Paraphrased split does not cover the original 1:1 (${para.length} vs ${original.length}, ${missing} missing)`);
  process.exit(1);
}
const byClass = {};
for (const r of original) byClass[r.constructionClass] = (byClass[r.constructionClass] ?? 0) + 1;

const files = {};
for (const [name, p] of Object.entries(src)) {
  const dest = join(dir, `${name}.jsonl`);
  copyFileSync(p, dest);
  files[name] = { file: `${name}.jsonl`, sha256: sha(dest), records: name === "original" ? original.length : para.length };
}
let paraphraser = null;
const paraStats = join(LAB, "data", "stats", "paraphrase.json");
if (existsSync(paraStats)) {
  const ps = JSON.parse(readFileSync(paraStats, "utf8"));
  if (ps.dataset === dataset && ps.split === "test") paraphraser = { model: ps.model, meanWordOverlap: ps.meanWordOverlapThisRun };
}
const manifest = {
  benchmark: version,
  dataset,
  frozenAt: new Date().toISOString(),
  records: original.length,
  byClass,
  variants: {
    original: files.original,
    shuffled: { derivedFrom: "original.jsonl", shuffleSeed, note: "runtime permutation of options per row, defer last (train/common.py permute_options)" },
    paraphrased: { ...files.paraphrased, paraphraser },
  },
  sources: Object.fromEntries(Object.entries(src).map(([k, p]) => [k, p.replace(LAB + "/", "").replace(LAB + "\\", "")])),
};
writeFileSync(join(dir, "manifest.json"), JSON.stringify(manifest, null, 2));
console.log(`benchmark ${version}: ${original.length} records (${Object.entries(byClass).map(([k, v]) => `${k} ${v}`).join(", ")}) -> ${dir}`);
