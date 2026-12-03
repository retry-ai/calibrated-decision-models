#!/usr/bin/env node
/**
 * Stage 00b — pull the TOL industry classifications and their correspondence
 * tables, so every company in the register can be normalized to one
 * classification (TOL 2025) regardless of which code set PRH recorded it in.
 *
 * Sources (both open data):
 *  - Statistics Finland classification API (data.stat.fi, CC BY 4.0):
 *    TOL 2008 and TOL 2025 code lists, and the correspondence maps
 *    2002→2008 and 2008→2025 (older PRH records carry pre-2008 codes).
 *  - PRH open data (avoindata.prh.fi, CC BY 4.0): the raw code lists PRH
 *    itself uses per typeCodeSet (TOIMI/TOIMI2/TOIMI3), kept for cross-checks.
 */
import { mkdirSync, writeFileSync, existsSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const LAB = join(dirname(fileURLToPath(import.meta.url)), "..");
const outDir = join(LAB, "data", "raw", "tol");
const manifestDir = join(LAB, "data", "manifests");
mkdirSync(outDir, { recursive: true });
mkdirSync(manifestDir, { recursive: true });

// Classifications change on the order of decades — once pulled, skip, so the
// dev iteration loop stays fast. --force refreshes.
const manifestPath = join(manifestDir, "00b-pull-tol.json");
if (existsSync(manifestPath) && !process.argv.includes("--force")) {
  console.log("TOL classifications already pulled (use --force to refresh)");
  process.exit(0);
}

const STATFI = "https://data.stat.fi/api/classifications/v2";
const files = [];

async function pull(url, file, { optional = false } = {}) {
  const res = await fetch(url, {
    headers: { "User-Agent": "decision-lab/0.1 (research data pipeline)" },
  });
  if (!res.ok) {
    const msg = `${file}: HTTP ${res.status} from ${url}`;
    if (optional) return void console.warn(`skip ${msg}`);
    throw new Error(msg);
  }
  const text = await res.text();
  writeFileSync(join(outDir, file), text);
  files.push({ file, bytes: text.length, url });
  console.log(`${file} — ${text.length} bytes`);
}

for (const lang of ["en", "fi"]) {
  await pull(
    `${STATFI}/classifications/toimiala_1_20080101/classificationItems?content=data&meta=max&lang=${lang}`,
    `tol2008.${lang}.json`,
  );
  await pull(
    `${STATFI}/classifications/toimiala_1_20250101/classificationItems?content=data&meta=max&lang=${lang}`,
    `tol2025.${lang}.json`,
  );
}
await pull(
  `${STATFI}/correspondenceTables/toimiala_1_20020101%23toimiala_1_20080101/maps?content=data&meta=min&lang=en`,
  "map-tol2002-tol2008.json",
);
await pull(
  `${STATFI}/correspondenceTables/toimiala_1_20080101%23toimiala_1_20250101/maps?content=data&meta=min&lang=en`,
  "map-tol2008-tol2025.json",
);

// PRH's own per-code-set lists (tab-separated code\tdescription lines).
// The endpoint requires a lang parameter but returns the same content for
// every value, so one fetch per set. Sets beyond these may appear later;
// unknown ones just fail and are skipped.
for (const set of ["TOIMI", "TOIMI2", "TOIMI3", "TOIMI4"]) {
  await pull(
    `https://avoindata.prh.fi/opendata-ytj-api/v3/description?code=${set}&lang=3`,
    `prh-${set.toLowerCase()}.tsv`,
    { optional: true },
  );
}

const manifest = {
  stage: "00b-pull-tol",
  sources: [
    "Statistics Finland classification API (data.stat.fi) — CC BY 4.0, attribution: Statistics Finland",
    "PRH open data (avoindata.prh.fi) — CC BY 4.0, attribution: Finnish Patent and Registration Office (PRH)",
  ],
  snapshotDate: new Date().toISOString().slice(0, 10),
  files,
  finishedAt: new Date().toISOString(),
};
writeFileSync(manifestPath, JSON.stringify(manifest, null, 2));
console.log(`COMPLETE: ${files.length} files → ${outDir}`);
