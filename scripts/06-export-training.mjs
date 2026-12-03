#!/usr/bin/env node
/**
 * Stage 06 — export audited scenarios as training data.
 *
 * Two files per split (train/val/test):
 *   sft.<split>.jsonl  — chat-style supervised pairs: the canonical
 *                        dispatcher prompt → {"choice": "<id or defer>"}
 *   soft.<split>.jsonl — option-distribution targets from the construction
 *                        class: clear 1.0 on the label; ambiguous 0.5/0.5
 *                        over the two labeled options; underspecified
 *                        0.5 area capability / 0.5 defer; out_of_scope 1.0
 *                        on defer. A four-point confidence ladder — the
 *                        teacher never sets targets (auditor, not oracle).
 *
 * Filtering: scenarios whose CLEAR label the auditor rejected are dropped by
 * default — on the clear class, teacher disagreement is a high-precision
 * broken-generation signal. Defer/ambiguous disagreements are kept (they are
 * exactly the hard cases the student must learn). --keep-all disables the
 * filter; unaudited datasets export with a warning.
 *
 * Splits are BY ORG (never by scenario) with a seeded hash: 80/10/10.
 * --holdout-classes 68,47 additionally forces every org in those TOL 2025
 * two-digit classes into the test split (generalization experiment E2).
 *
 * Usage:
 *   node scripts/06-export-training.mjs --dataset dev [--seed 42]
 *     [--keep-all] [--holdout-classes 68,47]
 */
import { readFileSync, writeFileSync, mkdirSync, existsSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { studentPrompt } from "./lib/student-prompt.mjs";

const LAB = join(dirname(fileURLToPath(import.meta.url)), "..");
const args = process.argv.slice(2);
function flag(name, fallback) {
  const i = args.indexOf(`--${name}`);
  return i >= 0 ? args[i + 1] : fallback;
}
const dataset = flag("dataset", "full");
const seed = Number(flag("seed", 42));
const keepAll = args.includes("--keep-all");
// E2 (held-out industries): --holdout-classes 41,47,62 names TOL 2025
// two-digit classes; --holdout-classes auto:N picks N deterministically
// (seeded hash over the classes that have at least --holdout-min-orgs
// organizations). Every organization in a held-out class goes to a
// fourth split, `unseen`, never to train/val/test, so the ordinary test
// split stays "held-out organizations from seen industries" and `unseen`
// is "held-out organizations from unseen industries".
const holdoutSpec = flag("holdout-classes", "") || "";
const holdoutMinOrgs = Number(flag("holdout-min-orgs", 5));
// --tag e2 writes soft.<dataset>-e2.* so an experiment never overwrites
// the dataset's canonical export (which frozen benchmarks were cut from).
const tag = flag("tag", "");
const outName = tag ? `${dataset}-${tag}` : dataset;

const auditedPath = join(LAB, "data", "scenarios", `${dataset}-audited.jsonl`);
const scenariosPath = join(LAB, "data", "scenarios", `${dataset}-scenarios.jsonl`);
const worldsPath = join(LAB, "data", "worlds", `${dataset}-orgs.enriched.jsonl`);
const srcPath = existsSync(auditedPath) ? auditedPath : scenariosPath;
if (!existsSync(srcPath)) {
  console.error(`Missing ${scenariosPath} — run stage 04 (and ideally stage 05) first`);
  process.exit(1);
}
if (srcPath === scenariosPath) console.warn("WARNING: exporting UNAUDITED scenarios (stage 05 not run)");
const rows = readFileSync(srcPath, "utf8").trim().split("\n").map((l) => JSON.parse(l));
const worlds = existsSync(worldsPath)
  ? new Map(readFileSync(worldsPath, "utf8").trim().split("\n").map((l) => {
      const w = JSON.parse(l);
      return [w.orgId, w];
    }))
  : new Map();

// --- filter: drop broken generations, keep hard cases ---
let dropped = 0;
const usable = rows.filter((r) => {
  if (keepAll || !r.audit) return true;
  if (r.constructionClass === "clear" && !r.audit.agrees) {
    dropped++;
    return false;
  }
  return true;
});

// --- org-level split (seeded hash), optional TOL-class holdout ---
function hash32(s, salt) {
  // Murmur-style mixing: sequential ids like org-001..org-050 differ in one
  // character, and a plain 31-multiplier hash sends them all to one split.
  let h = salt | 0;
  for (const ch of s) {
    h = Math.imul(h ^ ch.charCodeAt(0), 2654435761);
    h = (h << 13) | (h >>> 19);
  }
  h ^= h >>> 16;
  h = Math.imul(h, 0x85ebca6b);
  h ^= h >>> 13;
  h = Math.imul(h, 0xc2b2ae35);
  h ^= h >>> 16;
  return (h >>> 0) / 4294967296;
}
const orgsByClass = new Map();
for (const w of worlds.values()) {
  const c = w?.tol2025?.twoDigit;
  if (c) orgsByClass.set(c, (orgsByClass.get(c) ?? 0) + 1);
}
let holdoutClasses;
if (holdoutSpec.startsWith("auto:")) {
  const n = Number(holdoutSpec.slice(5));
  holdoutClasses = new Set(
    [...orgsByClass.entries()]
      .filter(([, count]) => count >= holdoutMinOrgs)
      .map(([c]) => c)
      .sort((a, b) => hash32(a, seed) - hash32(b, seed))
      .slice(0, n),
  );
} else {
  holdoutClasses = new Set(holdoutSpec.split(",").map((s) => s.trim()).filter(Boolean));
}
function splitOf(orgId) {
  const twoDigit = worlds.get(orgId)?.tol2025?.twoDigit;
  if (twoDigit && holdoutClasses.has(twoDigit)) return "unseen";
  const u = hash32(orgId, seed);
  return u < 0.8 ? "train" : u < 0.9 ? "val" : "test";
}

// The canonical student prompt lives in lib/student-prompt.mjs (shared with 04b).

function targetDistribution(s) {
  if (s.label.type === "option") return { [s.label.optionIds[0]]: 1 };
  if (s.label.type === "split")
    return Object.fromEntries(s.label.optionIds.map((id) => [id, 1 / s.label.optionIds.length]));
  if (s.label.type === "option_or_defer") return { [s.label.optionIds[0]]: 0.5, defer: 0.5 };
  return { defer: 1 };
}
function hardChoice(s) {
  if (s.label.type === "option") return s.label.optionIds[0];
  // Routing to the area capability is the platform's dispatcher semantics —
  // the capability's input schema drives the clarifying questions.
  if (s.label.type === "option_or_defer") return s.label.optionIds[0];
  if (s.label.type === "split")
    // Deterministic tie-break for the SFT view; the soft view carries the split.
    return s.label.optionIds[hash32(s.scenarioId, seed) < 0.5 ? 0 : 1];
  return "defer";
}

const outDir = join(LAB, "data", "training");
mkdirSync(outDir, { recursive: true });
mkdirSync(join(LAB, "data", "stats"), { recursive: true });
mkdirSync(join(LAB, "data", "manifests"), { recursive: true });

const buckets = { train: { sft: [], soft: [] }, val: { sft: [], soft: [] }, test: { sft: [], soft: [] } };
if (holdoutClasses.size > 0) buckets.unseen = { sft: [], soft: [] };
const counts = {};
for (const s of usable) {
  const split = splitOf(s.orgId);
  const prompt = studentPrompt(s);
  const optionIds = [...s.options.map((o) => o.id), "defer"];
  buckets[split].sft.push({
    scenarioId: s.scenarioId,
    messages: [
      { role: "user", content: prompt },
      { role: "assistant", content: JSON.stringify({ choice: hardChoice(s) }) },
    ],
  });
  buckets[split].soft.push({
    scenarioId: s.scenarioId,
    orgId: s.orgId,
    tol2025TwoDigit: worlds.get(s.orgId)?.tol2025?.twoDigit ?? null,
    constructionClass: s.constructionClass,
    prompt,
    options: optionIds,
    target: targetDistribution(s),
    audit: s.audit ? { choice: s.audit.choice, agrees: s.audit.agrees } : null,
  });
  counts[split] ??= {};
  counts[split][s.constructionClass] = (counts[split][s.constructionClass] ?? 0) + 1;
}
for (const [split, files] of Object.entries(buckets)) {
  writeFileSync(join(outDir, `sft.${outName}.${split}.jsonl`), files.sft.map((r) => JSON.stringify(r)).join("\n") + (files.sft.length ? "\n" : ""));
  writeFileSync(join(outDir, `soft.${outName}.${split}.jsonl`), files.soft.map((r) => JSON.stringify(r)).join("\n") + (files.soft.length ? "\n" : ""));
}

const stats = {
  stage: "06-export-training",
  dataset,
  seed,
  audited: srcPath === auditedPath,
  totalScenarios: rows.length,
  droppedBrokenClear: dropped,
  exported: usable.length,
  tag: tag || null,
  holdoutClasses: [...holdoutClasses].sort(),
  holdoutSpec: holdoutSpec || null,
  holdoutMinOrgs,
  holdoutOrgs: [...worlds.values()].filter((w) => holdoutClasses.has(w?.tol2025?.twoDigit)).length,
  holdoutByClass: Object.fromEntries([...holdoutClasses].sort().map((c) => [c, orgsByClass.get(c) ?? 0])),
  bySplit: Object.fromEntries(
    Object.entries(buckets).map(([k, v]) => [
      k,
      { records: v.sft.length, orgs: new Set(v.soft.map((r) => r.orgId)).size, byClass: counts[k] ?? {} },
    ]),
  ),
  generatedAt: new Date().toISOString(),
};
writeFileSync(join(LAB, "data", "stats", "training-export.json"), JSON.stringify(stats, null, 2));
writeFileSync(join(LAB, "data", "manifests", `06-export-training.${outName}.json`), JSON.stringify(stats, null, 2));
console.log(
  `${usable.length} exported (${dropped} broken clear dropped) → data/training/{sft,soft}.${outName}.{${Object.keys(buckets).join(",")}}.jsonl` +
    (holdoutClasses.size ? ` | unseen industries: ${[...holdoutClasses].sort().join(",")}` : "") +
    "\n" +
    Object.entries(stats.bySplit).map(([k, v]) => `${k}: ${v.records} records / ${v.orgs} orgs`).join(" | "),
);
