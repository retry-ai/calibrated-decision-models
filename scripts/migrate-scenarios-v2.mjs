#!/usr/bin/env node
/**
 * One-off migration: decision schema v1 → v2.
 *
 * v2 relabels the underspecified class from pure defer to
 * option_or_defer over the area capability (the teacher audit showed the
 * old label contradicted the platform's own dispatcher semantics). The
 * area capability is not stored in v1 records, so it is recovered by
 * deterministically replaying stage 04's plan construction (same worlds,
 * seed, mix and language flags) — the replay is verified against the
 * file's scenarioIds and the migration aborts on any mismatch.
 *
 * Rewrites in place:
 *   - <dataset>-scenarios.jsonl   labels + decisionSchemaVersion
 *   - <dataset>-audited.jsonl     same, plus agrees recomputed from the
 *                                 stored teacher choice (no re-audit)
 *   - <dataset>-disagreements.jsonl and stats/audit.json recomputed
 *
 * Usage (flags must match the original stage 04 run):
 *   node scripts/migrate-scenarios-v2.mjs --dataset dev [--seed 42]
 *     [--mix clear=5,ambiguous=3,out_of_scope=1,underspecified=1]
 *     [--languages en=0.85,fi=0.15]
 */
import { readFileSync, writeFileSync, existsSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const LAB = join(dirname(fileURLToPath(import.meta.url)), "..");
const args = process.argv.slice(2);
function flag(name, fallback) {
  const i = args.indexOf(`--${name}`);
  return i >= 0 ? args[i + 1] : fallback;
}
const dataset = flag("dataset", "dev");
const seed = Number(flag("seed", 42));
const mix = Object.fromEntries(
  flag("mix", "clear=5,ambiguous=3,out_of_scope=1,underspecified=1")
    .split(",").map((kv) => kv.split("=").map((s) => s.trim())).map(([k, v]) => [k, Number(v)]),
);
const langMix = Object.fromEntries(
  flag("languages", "en=0.85,fi=0.15")
    .split(",").map((kv) => kv.split("=").map((s) => s.trim())).map(([k, v]) => [k, Number(v)]),
);
const fiShare = (langMix.fi ?? 0) / (Object.values(langMix).reduce((a, b) => a + b, 0) || 1);

const worldsPath = join(LAB, "data", "worlds", `${dataset}-orgs.enriched.jsonl`);
const scenariosPath = join(LAB, "data", "scenarios", `${dataset}-scenarios.jsonl`);
for (const p of [worldsPath, scenariosPath]) {
  if (!existsSync(p)) {
    console.error(`Missing ${p}`);
    process.exit(1);
  }
}
const worlds = readFileSync(worldsPath, "utf8").trim().split("\n").map((l) => JSON.parse(l));

// --- replay stage 04's deterministic plan construction (MUST mirror it) ---
function mulberry32(a) {
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const CLASSES = ["clear", "ambiguous", "out_of_scope", "underspecified"];
const planById = new Map();
for (let wi = 0; wi < worlds.length; wi++) {
  const world = worlds[wi];
  const rand = mulberry32(seed * 100003 + wi);
  const caps = world.capabilities ?? [];
  if (caps.length < 2) continue;
  const pick = () => caps[Math.floor(rand() * caps.length)];
  let n = 0;
  for (const cls of CLASSES) {
    for (let k = 0; k < (mix[cls] ?? 0); k++) {
      void (rand() < fiShare); // language draw
      void (rand() < 0.7); // senderRole draw
      let a = pick();
      let b = pick();
      while (caps.length > 1 && b.id === a.id) b = pick();
      const scenarioId = `${world.orgId}-s${String(++n).padStart(2, "0")}-${cls}`;
      planById.set(scenarioId, { cls, a, b });
    }
  }
}

function migrateLabel(r) {
  if (r.decisionSchemaVersion >= 2) return r;
  const plan = planById.get(r.scenarioId);
  if (!plan || plan.cls !== r.constructionClass) {
    console.error(`Replay mismatch at ${r.scenarioId} — flags differ from the original run; aborting.`);
    process.exit(1);
  }
  const label =
    r.constructionClass === "underspecified"
      ? { type: "option_or_defer", optionIds: [plan.a.id] }
      : r.label;
  return { ...r, decisionSchemaVersion: 2, label };
}
function agrees(s, choice) {
  if (s.label.type === "option") return choice === s.label.optionIds[0];
  if (s.label.type === "split") return choice === "defer" || s.label.optionIds.includes(choice);
  if (s.label.type === "option_or_defer") return choice === "defer" || s.label.optionIds.includes(choice);
  return choice === "defer";
}

const scenarios = readFileSync(scenariosPath, "utf8").trim().split("\n").map((l) => migrateLabel(JSON.parse(l)));
writeFileSync(scenariosPath, scenarios.map((r) => JSON.stringify(r)).join("\n") + "\n");
console.log(`${scenariosPath}: ${scenarios.length} records migrated to schema v2`);

const auditedPath = join(LAB, "data", "scenarios", `${dataset}-audited.jsonl`);
if (existsSync(auditedPath)) {
  const audited = readFileSync(auditedPath, "utf8").trim().split("\n").map((l) => {
    const r = migrateLabel(JSON.parse(l));
    return { ...r, audit: { ...r.audit, agrees: agrees(r, r.audit.choice) } };
  });
  writeFileSync(auditedPath, audited.map((r) => JSON.stringify(r)).join("\n") + "\n");

  const perClass = {};
  for (const r of audited) {
    const c = (perClass[r.constructionClass] ??= { total: 0, agree: 0 });
    c.total++;
    if (r.audit.agrees) c.agree++;
  }
  const agreement = Object.fromEntries(
    Object.entries(perClass).map(([k, v]) => [k, { ...v, rate: Number((v.agree / v.total).toFixed(3)) }]),
  );
  const disagreements = audited.filter((r) => !r.audit.agrees);
  writeFileSync(
    join(LAB, "data", "scenarios", `${dataset}-disagreements.jsonl`),
    disagreements.map((r) => JSON.stringify(r)).join("\n") + (disagreements.length ? "\n" : ""),
  );
  const overall = Number((audited.filter((r) => r.audit.agrees).length / audited.length).toFixed(3));
  const statsPath = join(LAB, "data", "stats", "audit.json");
  const prev = existsSync(statsPath) ? JSON.parse(readFileSync(statsPath, "utf8")) : {};
  writeFileSync(
    statsPath,
    JSON.stringify(
      { ...prev, overallAgreement: overall, agreementByClass: agreement, disagreements: disagreements.length, migratedToSchemaV2: new Date().toISOString() },
      null,
      2,
    ),
  );
  console.log(
    `${auditedPath}: re-scored — overall ${(overall * 100).toFixed(1)}% | ` +
      Object.entries(agreement).map(([k, v]) => `${k} ${(v.rate * 100).toFixed(0)}%`).join(", ") +
      ` | disagreements: ${disagreements.length}`,
  );
} else {
  console.log("No audited file — scenarios migrated only.");
}
