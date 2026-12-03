#!/usr/bin/env node
/**
 * Stage 00 — pull the PRH (Finnish Patent and Registration Office) open-data
 * company register into local shards.
 *
 * Source: https://avoindata.prh.fi/opendata-ytj-api/v3/companies
 * License of the data: Creative Commons Attribution 4.0 (attribution: PRH /
 * Finnish Business Information System). The manifest written by this stage
 * carries that attribution; every downstream artifact must keep it.
 *
 * The API serves 100 companies per page and allows deep pagination (~8.3k
 * pages for the full register). Raw records are stored verbatim, one JSON
 * object per line, in gzipped shards of PAGES_PER_SHARD pages — extraction
 * and scrubbing happen in later stages so a re-pull is never needed to
 * change a parsing decision.
 *
 * Usage:
 *   node scripts/00-pull-prh.mjs                  # full pull, resumable
 *   node scripts/00-pull-prh.mjs --max-pages 3    # smoke test
 *   node scripts/00-pull-prh.mjs --dev-pages 10 --seed 42
 *       # "dev" dataset: N seeded random pages scattered across the whole
 *       # register (page order follows business-id age, so consecutive
 *       # pages are badly skewed — scattered pages stay representative).
 *       # Small, non-resumable, re-pulled at will; downstream stages read
 *       # it via --dataset dev for fast iteration.
 *   node scripts/00-pull-prh.mjs --start 2024-01-01 --end 2024-06-30
 *                                                 # registration-date window
 *   node scripts/00-pull-prh.mjs --delay-ms 300   # politeness knob
 */
import { mkdirSync, readFileSync, writeFileSync, existsSync } from "node:fs";
import { createHash } from "node:crypto";
import { gzipSync } from "node:zlib";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const BASE = "https://avoindata.prh.fi/opendata-ytj-api/v3/companies";
const PAGES_PER_SHARD = 100; // 10k companies per shard, ~25 MB pre-gzip
const LAB = join(dirname(fileURLToPath(import.meta.url)), "..");

const args = process.argv.slice(2);
function flag(name, fallback) {
  const i = args.indexOf(`--${name}`);
  return i >= 0 ? args[i + 1] : fallback;
}
const maxPages = Number(flag("max-pages", Infinity));
const delayMs = Number(flag("delay-ms", 150));
const windowStart = flag("start");
const windowEnd = flag("end");
const devPages = Number(flag("dev-pages", 0));
const seed = Number(flag("seed", 42));

// A date window or dev sample is a separate dataset, so it gets its own
// directory and state — it never mixes with the full snapshot.
const label = devPages > 0 ? "dev" : windowStart ? `window-${windowStart}_${windowEnd ?? "open"}` : "full";
const rawDir = join(LAB, "data", "raw", "prh", label);
const manifestDir = join(LAB, "data", "manifests");
mkdirSync(rawDir, { recursive: true });
mkdirSync(manifestDir, { recursive: true });

const statePath = join(rawDir, "state.json");
const state = existsSync(statePath)
  ? JSON.parse(readFileSync(statePath, "utf8"))
  : { nextPage: 1, records: 0, shards: [], snapshotDate: new Date().toISOString().slice(0, 10) };

function query(page) {
  const params = new URLSearchParams({ page: String(page) });
  if (windowStart) params.set("registrationDateStart", windowStart);
  if (windowEnd) params.set("registrationDateEnd", windowEnd);
  return `${BASE}?${params}`;
}

// Same deterministic PRNG the sandbox prelude uses — seeded dev samples
// must be reproducible across machines.
function mulberry32(a) {
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

async function fetchPage(page) {
  for (let attempt = 0; attempt < 5; attempt++) {
    try {
      const res = await fetch(query(page), {
        headers: { "User-Agent": "decision-lab/0.1 (research data pipeline)" },
      });
      if (res.status === 200) return res.json();
      if (res.status === 404) return { companies: [] };
      throw new Error(`HTTP ${res.status}`);
    } catch (err) {
      const wait = 1000 * 2 ** attempt;
      console.warn(`page ${page}: ${err.message ?? err} — retry in ${wait}ms`);
      await new Promise((r) => setTimeout(r, wait));
    }
  }
  throw new Error(`page ${page}: giving up after 5 attempts`);
}

const t0 = Date.now();

if (devPages > 0) {
  // Dev sample: seeded so iterations compare like-for-like, small enough to
  // re-pull in seconds, written as a single shard with fresh state each run.
  const rand = mulberry32(seed);
  const first = await fetchPage(1);
  const lastPage = Math.max(1, Math.ceil((first.totalResults ?? 100) / 100));
  const pages = new Set([1]);
  while (pages.size < Math.min(devPages, lastPage)) pages.add(1 + Math.floor(rand() * lastPage));
  const lines = first.companies.map((c) => JSON.stringify(c));
  for (const p of [...pages].sort((a, b) => a - b)) {
    if (p === 1) continue;
    const body = await fetchPage(p);
    for (const c of body.companies ?? []) lines.push(JSON.stringify(c));
    if (delayMs > 0) await new Promise((r) => setTimeout(r, delayMs));
  }
  const buf = gzipSync(lines.join("\n") + "\n");
  writeFileSync(join(rawDir, "companies-dev.jsonl.gz"), buf);
  const devState = {
    nextPage: null,
    records: lines.length,
    shards: [
      {
        file: "companies-dev.jsonl.gz",
        pages: [...pages].sort((a, b) => a - b),
        records: lines.length,
        sha256: createHash("sha256").update(buf).digest("hex"),
      },
    ],
    totalResults: first.totalResults,
    snapshotDate: new Date().toISOString().slice(0, 10),
    seed,
  };
  writeFileSync(statePath, JSON.stringify(devState, null, 2));
  writeFileSync(
    join(manifestDir, `00-pull-prh.dev.json`),
    JSON.stringify(
      {
        stage: "00-pull-prh",
        dataset: "dev",
        source: "PRH / Finnish Business Information System open data (avoindata.prh.fi)",
        license: "CC BY 4.0 — attribution: Finnish Patent and Registration Office (PRH)",
        endpoint: BASE,
        snapshotDate: devState.snapshotDate,
        seed,
        pages: devState.shards[0].pages,
        recordsPulled: lines.length,
        complete: true,
        pulledInMs: Date.now() - t0,
        finishedAt: new Date().toISOString(),
      },
      null,
      2,
    ),
  );
  console.log(`DEV: ${lines.length} records from ${pages.size} scattered pages (seed ${seed}) → ${rawDir}`);
  process.exit(0);
}

let totalResults = state.totalResults;
let page = state.nextPage;
let done = false;

while (!done && page <= maxPages) {
  // One shard = PAGES_PER_SHARD consecutive pages, buffered then written
  // atomically; state advances only on a completed shard, so an interrupted
  // run resumes at the shard boundary with no partial files.
  const shardFirstPage = page;
  const lines = [];
  for (let i = 0; i < PAGES_PER_SHARD && page <= maxPages; i++, page++) {
    const body = await fetchPage(page);
    totalResults ??= body.totalResults;
    const companies = body.companies ?? [];
    for (const c of companies) lines.push(JSON.stringify(c));
    if (companies.length === 0) {
      done = true;
      break;
    }
    if (delayMs > 0) await new Promise((r) => setTimeout(r, delayMs));
    if (page % 25 === 0) {
      const pct = totalResults ? ((state.records + lines.length) / totalResults) * 100 : 0;
      console.log(`page ${page} — ${state.records + lines.length} records (${pct.toFixed(1)}%)`);
    }
  }
  if (lines.length > 0) {
    const shardName = `companies-${String(shardFirstPage).padStart(6, "0")}.jsonl.gz`;
    const buf = gzipSync(lines.join("\n") + "\n");
    writeFileSync(join(rawDir, shardName), buf);
    state.shards.push({
      file: shardName,
      firstPage: shardFirstPage,
      records: lines.length,
      sha256: createHash("sha256").update(buf).digest("hex"),
    });
    state.records += lines.length;
  }
  state.nextPage = page;
  state.totalResults = totalResults;
  writeFileSync(statePath, JSON.stringify(state, null, 2));
  if (page > maxPages) break;
}

const complete = done || state.records >= (totalResults ?? Infinity);
const manifest = {
  stage: "00-pull-prh",
  dataset: label,
  source: "PRH / Finnish Business Information System open data (avoindata.prh.fi)",
  license: "CC BY 4.0 — attribution: Finnish Patent and Registration Office (PRH)",
  endpoint: BASE,
  snapshotDate: state.snapshotDate,
  totalResultsReported: totalResults ?? null,
  recordsPulled: state.records,
  shards: state.shards.length,
  complete,
  pulledInMs: Date.now() - t0,
  finishedAt: new Date().toISOString(),
};
writeFileSync(join(manifestDir, `00-pull-prh.${label}.json`), JSON.stringify(manifest, null, 2));
console.log(
  `${complete ? "COMPLETE" : "PARTIAL"}: ${state.records} records in ${state.shards.length} shard(s) → ${rawDir}`,
);
