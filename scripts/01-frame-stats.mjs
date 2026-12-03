#!/usr/bin/env node
/**
 * Stage 01 — build the sampling-frame statistics from the raw PRH shards.
 *
 * Output: data/stats/frame.json — the numbers the org-world sampler (stage 02)
 * draws from and the paper's data section cites. Nothing here re-fetches:
 * stage 01 is a pure function of the shards on disk.
 *
 * TOL code sets: PRH records carry mainBusinessLine codes in several vintages
 * (typeCodeSet TOIMI/TOIMI2/TOIMI3). Rather than hardcoding which set is
 * which TOL vintage, each set's vintage is detected empirically by testing
 * its codes against the official code lists pulled in stage 00b, and the
 * detection result is itself reported — so a wrong assumption would be
 * visible in the stats instead of silently skewing the frame.
 *
 * Usage: node scripts/01-frame-stats.mjs [--dataset full]
 */
import { readdirSync, readFileSync, writeFileSync, mkdirSync, existsSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const LAB = join(dirname(fileURLToPath(import.meta.url)), "..");
const args = process.argv.slice(2);
const dataset = args.includes("--dataset") ? args[args.indexOf("--dataset") + 1] : "full";
const rawDir = join(LAB, "data", "raw", "prh", dataset);
const tolDir = join(LAB, "data", "raw", "tol");
const statsDir = join(LAB, "data", "stats");
mkdirSync(statsDir, { recursive: true });

if (!existsSync(rawDir)) {
  console.error(`No raw dataset at ${rawDir} — run scripts/00-pull-prh.mjs first`);
  process.exit(1);
}

// --- official TOL vocabularies (optional: stats degrade gracefully without) ---
function loadCodes(file, pick) {
  const path = join(tolDir, file);
  if (!existsSync(path)) return null;
  return new Set(JSON.parse(readFileSync(path, "utf8")).map(pick).filter(Boolean));
}
const tol2008 = loadCodes("tol2008.en.json", (i) => i.code ?? i.localId?.split("/").pop());
const tol2025 = loadCodes("tol2025.en.json", (i) => i.code ?? i.localId?.split("/").pop());
function loadMap(file) {
  const path = join(tolDir, file);
  if (!existsSync(path)) return null;
  const map = new Map();
  for (const m of JSON.parse(readFileSync(path, "utf8"))) {
    const src = m.sourceLocalId?.split("/").pop();
    const tgt = m.targetLocalId?.split("/").pop();
    // Many-to-many maps: keep the first target per source — frame statistics
    // at 2-digit granularity are insensitive to the tie-break.
    if (src && tgt && !map.has(src)) map.set(src, tgt);
  }
  return map;
}
const map0208 = loadMap("map-tol2002-tol2008.json");
const map0825 = loadMap("map-tol2008-tol2025.json");
const map2002src = map0208 ? new Set(map0208.keys()) : null;

if (!tol2008 || !tol2025 || !map0208 || !map0825) {
  console.error(
    "ERROR: TOL vocabularies/maps missing from data/raw/tol — vintage detection and\n" +
      "normalization would silently produce zeros. Run: npm run tol (scripts/00b-pull-tol.mjs)",
  );
  process.exit(1);
}

// --- single pass over shards ---
const counters = {
  records: 0,
  companyForms: {},
  tradeRegisterStatus: {},
  status: {},
  typeCodeSets: {},
  businessLineLangs: { fi: 0, sv: 0, en: 0 },
  hasBusinessLine: 0,
  registrationYears: {},
};
const codesBySet = {}; // typeCodeSet -> Map(code -> count)

const shardFiles = readdirSync(rawDir).filter((f) => f.endsWith(".jsonl.gz")).sort();
for (const f of shardFiles) {
  const text = gunzipSync(readFileSync(join(rawDir, f))).toString("utf8");
  for (const line of text.split("\n")) {
    if (!line) continue;
    const c = JSON.parse(line);
    counters.records++;

    const form = (c.companyForms ?? []).findLast((x) => !x.endDate) ?? (c.companyForms ?? []).at(-1);
    const formName = form?.descriptions?.find((d) => d.languageCode === "3")?.description ?? "unknown";
    counters.companyForms[formName] = (counters.companyForms[formName] ?? 0) + 1;

    counters.tradeRegisterStatus[c.tradeRegisterStatus ?? "none"] =
      (counters.tradeRegisterStatus[c.tradeRegisterStatus ?? "none"] ?? 0) + 1;
    counters.status[c.status ?? "none"] = (counters.status[c.status ?? "none"] ?? 0) + 1;

    const year = (c.registrationDate ?? c.businessId?.registrationDate ?? "").slice(0, 4);
    if (year) counters.registrationYears[year] = (counters.registrationYears[year] ?? 0) + 1;

    const bl = c.mainBusinessLine;
    if (bl?.type) {
      counters.hasBusinessLine++;
      const set = bl.typeCodeSet ?? "none";
      counters.typeCodeSets[set] = (counters.typeCodeSets[set] ?? 0) + 1;
      (codesBySet[set] ??= new Map()).set(bl.type, (codesBySet[set].get(bl.type) ?? 0) + 1);
      for (const d of bl.descriptions ?? []) {
        if (d.languageCode === "1") counters.businessLineLangs.fi++;
        else if (d.languageCode === "2") counters.businessLineLangs.sv++;
        else if (d.languageCode === "3") counters.businessLineLangs.en++;
      }
    }
  }
  console.log(`${f}: ${counters.records} records so far`);
}

// --- detect each code set's TOL vintage against the official vocabularies ---
const vintageDetection = {};
for (const [set, codes] of Object.entries(codesBySet)) {
  const sample = [...codes.keys()];
  const hit = (vocab) => (vocab ? sample.filter((c) => vocab.has(c)).length / sample.length : null);
  const scores = { tol2002: hit(map2002src), tol2008: hit(tol2008), tol2025: hit(tol2025) };
  const best = Object.entries(scores)
    .filter(([, v]) => v !== null)
    .sort((a, b) => b[1] - a[1])[0];
  vintageDetection[set] = {
    distinctCodes: sample.length,
    matchRates: scores,
    detected: best && best[1] > 0.5 ? best[0] : "unknown",
  };
}

// --- normalize everything to TOL 2025 and aggregate at 2-digit level ---
function toTol2025(code, vintage) {
  if (vintage === "tol2025") return code;
  if (vintage === "tol2008") return map0825?.get(code) ?? null;
  if (vintage === "tol2002") {
    const mid = map0208?.get(code);
    return mid ? map0825?.get(mid) ?? null : null;
  }
  return null;
}
const tol2025TwoDigit = {};
let normalized = 0;
let unnormalizable = 0;
for (const [set, codes] of Object.entries(codesBySet)) {
  const vintage = vintageDetection[set]?.detected;
  for (const [code, n] of codes) {
    const mapped = toTol2025(code, vintage);
    if (mapped) {
      normalized += n;
      const two = mapped.slice(0, 2);
      tol2025TwoDigit[two] = (tol2025TwoDigit[two] ?? 0) + n;
    } else {
      unnormalizable += n;
    }
  }
}

const topClasses = Object.entries(tol2025TwoDigit)
  .sort((a, b) => b[1] - a[1])
  .slice(0, 20)
  .map(([code, n]) => ({ tol2025TwoDigit: code, companies: n }));

// Carry the pull's snapshot date into the stats so the paper can cite the
// dataset it was actually rendered from, dev or full alike.
const pullState = JSON.parse(readFileSync(join(rawDir, "state.json"), "utf8"));

const stats = {
  stage: "01-frame-stats",
  dataset,
  snapshotDate: pullState.snapshotDate ?? "unknown",
  // Size of the whole register as reported by the API at pull time — the
  // paper cites this alongside how many records this dataset actually holds.
  registerTotal: pullState.totalResults ?? null,
  shards: shardFiles.length,
  totalRecords: counters.records,
  limitedCompanies: counters.companyForms["Limited company"] ?? 0,
  companyForms: counters.companyForms,
  tradeRegisterStatus: counters.tradeRegisterStatus,
  status: counters.status,
  businessLine: {
    withCode: counters.hasBusinessLine,
    typeCodeSets: counters.typeCodeSets,
    vintageDetection,
    normalizedToTol2025: normalized,
    unnormalizable,
    descriptionLanguages: counters.businessLineLangs,
  },
  tol2025TwoDigitTop20: topClasses,
  tol2025TwoDigitAll: tol2025TwoDigit,
  registrationYears: counters.registrationYears,
  generatedAt: new Date().toISOString(),
};
writeFileSync(join(statsDir, "frame.json"), JSON.stringify(stats, null, 2));
console.log(
  `frame.json: ${counters.records} records, ${normalized} normalized to TOL 2025, ` +
    `${unnormalizable} unnormalizable, sets: ${JSON.stringify(counters.typeCodeSets)}`,
);
