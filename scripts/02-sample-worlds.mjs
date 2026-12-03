#!/usr/bin/env node
/**
 * Stage 02 — sample organization worlds from the register frame.
 *
 * Draws a stratified sample of living limited companies (proportional to the
 * TOL 2025 two-digit distribution of the eligible pool) and emits one org
 * world per draw: fictional identity + real industry class + official TOL
 * labels as conditioning text. Later stages (LLM generation) fill in agents,
 * capability rosters and connections.
 *
 * Identity-free by construction: this stage never reads company names or
 * business IDs out of the register records — only the industry code, status,
 * form and registration year. No released artifact can contain a register
 * identity because none ever enters the pipeline past this point.
 *
 * Requires stage 01 (frame.json supplies the per-code-set vintage detection).
 *
 * Usage:
 *   node scripts/02-sample-worlds.mjs --dataset dev --orgs 50 --seed 42
 *   node scripts/02-sample-worlds.mjs --dataset full --orgs 500
 */
import { readdirSync, readFileSync, writeFileSync, mkdirSync, existsSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const LAB = join(dirname(fileURLToPath(import.meta.url)), "..");
const args = process.argv.slice(2);
function flag(name, fallback) {
  const i = args.indexOf(`--${name}`);
  return i >= 0 ? args[i + 1] : fallback;
}
const dataset = flag("dataset", "full");
const orgCount = Number(flag("orgs", 50));
const seed = Number(flag("seed", 42));
const forms = flag("forms", "Limited company").split(",");

const rawDir = join(LAB, "data", "raw", "prh", dataset);
const tolDir = join(LAB, "data", "raw", "tol");
const framePath = join(LAB, "data", "stats", "frame.json");
const worldsDir = join(LAB, "data", "worlds");
mkdirSync(worldsDir, { recursive: true });
mkdirSync(join(LAB, "data", "manifests"), { recursive: true });

for (const [path, hint] of [
  [rawDir, "run scripts/00-pull-prh.mjs"],
  [framePath, "run scripts/01-frame-stats.mjs"],
]) {
  if (!existsSync(path)) {
    console.error(`Missing ${path} — ${hint} first`);
    process.exit(1);
  }
}
const frame = JSON.parse(readFileSync(framePath, "utf8"));
if (frame.dataset !== dataset) {
  console.error(`frame.json was computed for dataset "${frame.dataset}", not "${dataset}" — rerun stage 01`);
  process.exit(1);
}

function mulberry32(a) {
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const rand = mulberry32(seed);

// --- TOL labels and normalization (vintage detection comes from stage 01) ---
function loadLabels(file) {
  const items = JSON.parse(readFileSync(join(tolDir, file), "utf8"));
  const map = new Map();
  for (const i of items) {
    const code = i.code ?? i.localId?.split("/").pop();
    const name = i.classificationItemNames?.[0]?.name ?? i.name;
    if (code && name) map.set(code, name);
  }
  return map;
}
const labelsEn = loadLabels("tol2025.en.json");
const labelsFi = loadLabels("tol2025.fi.json");
function loadMap(file) {
  const map = new Map();
  for (const m of JSON.parse(readFileSync(join(tolDir, file), "utf8"))) {
    const src = m.sourceLocalId?.split("/").pop();
    const tgt = m.targetLocalId?.split("/").pop();
    if (src && tgt && !map.has(src)) map.set(src, tgt);
  }
  return map;
}
const map0208 = loadMap("map-tol2002-tol2008.json");
const map0825 = loadMap("map-tol2008-tol2025.json");
const vintages = frame.businessLine.vintageDetection;
function toTol2025(code, set) {
  const vintage = vintages[set]?.detected;
  if (vintage === "tol2025") return code;
  if (vintage === "tol2008") return map0825.get(code) ?? null;
  if (vintage === "tol2002") {
    const mid = map0208.get(code);
    return mid ? map0825.get(mid) ?? null : null;
  }
  return null;
}

// --- collect the eligible pool (industry class + year only, no identities) ---
const pool = [];
for (const f of readdirSync(rawDir).filter((f) => f.endsWith(".jsonl.gz")).sort()) {
  for (const line of gunzipSync(readFileSync(join(rawDir, f))).toString("utf8").split("\n")) {
    if (!line) continue;
    const c = JSON.parse(line);
    if (c.tradeRegisterStatus !== "1") continue; // 1 = registered (alive)
    const form = (c.companyForms ?? []).findLast((x) => !x.endDate);
    const formName = form?.descriptions?.find((d) => d.languageCode === "3")?.description;
    if (!forms.includes(formName)) continue;
    const bl = c.mainBusinessLine;
    if (!bl?.type) continue;
    const tol = toTol2025(bl.type, bl.typeCodeSet ?? "none");
    if (!tol) continue;
    pool.push({
      tol2025: tol,
      twoDigit: tol.slice(0, 2),
      registrationYear: Number((c.registrationDate ?? "").slice(0, 4)) || null,
    });
  }
}
if (pool.length === 0) {
  console.error("Eligible pool is empty — check dataset and filters");
  process.exit(1);
}

// --- stratified allocation over two-digit classes (largest remainder) ---
const byClass = new Map();
for (const p of pool) (byClass.get(p.twoDigit) ?? byClass.set(p.twoDigit, []).get(p.twoDigit)).push(p);
const target = Math.min(orgCount, pool.length);
const alloc = [...byClass.entries()].map(([cls, items]) => {
  const exact = (items.length / pool.length) * target;
  return { cls, items, base: Math.floor(exact), frac: exact - Math.floor(exact) };
});
let assigned = alloc.reduce((s, a) => s + a.base, 0);
alloc.sort((a, b) => b.frac - a.frac);
for (const a of alloc) {
  if (assigned >= target) break;
  if (a.base < a.items.length) {
    a.base++;
    assigned++;
  }
}

// --- fictional identities (deterministic from the seed) ---
const SYL_A = ["Val", "Poh", "Kes", "Tam", "Sil", "Nor", "Lah", "Kuu", "Sal", "Ver", "Rai", "Hel", "Kar", "Lin", "Mer", "Tuo"];
const SYL_B = ["mio", "ko", "ta", "ne", "vi", "ra", "sto", "la", "mi", "re", "no", "sa", "ma", "ri"];
const TAILS = ["", "", "", "", " Group", " Partners", " Palvelut"];
const usedNames = new Set();
function fictionalName() {
  for (;;) {
    const name =
      SYL_A[Math.floor(rand() * SYL_A.length)] +
      SYL_B[Math.floor(rand() * SYL_B.length)] +
      SYL_B[Math.floor(rand() * SYL_B.length)] +
      TAILS[Math.floor(rand() * TAILS.length)] +
      " Oy";
    if (!usedNames.has(name)) {
      usedNames.add(name);
      return name;
    }
  }
}
function fictionalBusinessId() {
  // Valid y-tunnus checksum so the string is format-realistic; the identity
  // is synthetic and flagged as such in every record.
  const weights = [7, 9, 10, 5, 8, 4, 2];
  for (;;) {
    const digits = Array.from({ length: 7 }, () => Math.floor(rand() * 10));
    const r = digits.reduce((s, d, i) => s + d * weights[i], 0) % 11;
    if (r === 1) continue;
    return `${digits.join("")}-${r === 0 ? 0 : 11 - r}`;
  }
}

// --- emit worlds ---
const worlds = [];
alloc.sort((a, b) => a.cls.localeCompare(b.cls));
for (const { cls, items, base } of alloc) {
  // Seeded partial shuffle: pick `base` distinct items.
  const idx = items.map((_, i) => i);
  for (let i = 0; i < base; i++) {
    const j = i + Math.floor(rand() * (idx.length - i));
    [idx[i], idx[j]] = [idx[j], idx[i]];
    const src = items[idx[i]];
    worlds.push({
      worldSchemaVersion: 1,
      orgId: `org-${String(worlds.length + 1).padStart(3, "0")}`,
      identity: "fictional",
      name: fictionalName(),
      businessId: fictionalBusinessId(),
      tol2025: {
        code: src.tol2025,
        twoDigit: cls,
        labelEn: labelsEn.get(src.tol2025) ?? labelsEn.get(cls) ?? null,
        labelFi: labelsFi.get(src.tol2025) ?? labelsFi.get(cls) ?? null,
      },
      ageBucket:
        src.registrationYear == null
          ? null
          : src.registrationYear >= 2015
            ? "young"
            : src.registrationYear >= 1995
              ? "established"
              : "legacy",
      // Filled by later stages (LLM world enrichment):
      agents: null,
      capabilities: null,
      connections: null,
    });
  }
}

const outPath = join(worldsDir, `${dataset}-orgs.jsonl`);
writeFileSync(outPath, worlds.map((w) => JSON.stringify(w)).join("\n") + "\n");

const classCounts = {};
for (const w of worlds) classCounts[w.tol2025.twoDigit] = (classCounts[w.tol2025.twoDigit] ?? 0) + 1;
const stats = {
  stage: "02-sample-worlds",
  dataset,
  seed,
  orgs: worlds.length,
  eligiblePool: pool.length,
  forms,
  byTwoDigit: classCounts,
  generatedAt: new Date().toISOString(),
};
writeFileSync(join(LAB, "data", "stats", "worlds.json"), JSON.stringify(stats, null, 2));
writeFileSync(
  join(LAB, "data", "manifests", `02-sample-worlds.${dataset}.json`),
  JSON.stringify({ ...stats, output: `data/worlds/${dataset}-orgs.jsonl` }, null, 2),
);
console.log(
  `${worlds.length} org worlds from an eligible pool of ${pool.length} (seed ${seed}) → ${outPath}\n` +
    `classes: ${Object.entries(classCounts).sort((a, b) => b[1] - a[1]).slice(0, 8).map(([c, n]) => `${c}:${n}`).join(" ")}`,
);
