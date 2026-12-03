#!/usr/bin/env node
/**
 * Render paper/paper.md from paper/paper.template.md.
 *
 * Placeholders:
 *   {{stat:frame.totalRecords}}                — data/stats/frame.json → .totalRecords
 *   {{manifest:00-pull-prh.full.snapshotDate}} — data/manifests/00-pull-prh.full.json
 *
 * The <file> part is matched greedily against the JSON files present, so
 * manifest names containing dots (00-pull-prh.full) work without escaping.
 *
 * Strict mode (default) exits non-zero on any unresolved placeholder: the
 * rendered paper cannot cite a number the pipeline did not produce.
 * --draft renders anyway, marking gaps as ⟨MISSING …⟩ and listing them.
 */
import { readFileSync, writeFileSync, readdirSync, existsSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const LAB = join(dirname(fileURLToPath(import.meta.url)), "..");
const draft = process.argv.includes("--draft");
// --data <dir> reads stats and manifests from another checkout's data/
// (data/ is gitignored, so a fresh worktree has none of its own).
const dataFlag = process.argv.indexOf("--data");
const DATA = dataFlag > -1 ? process.argv[dataFlag + 1] : join(LAB, "data");

// Recursive: data/stats/bench-v1/model/shuffled.json is referenced as
// {{stat:bench-v1/model/shuffled.temperatureScaled.byClass.ambiguous.accuracy}}.
function loadDir(dir, prefix = "") {
  const out = {};
  if (!existsSync(dir)) return out;
  for (const f of readdirSync(dir, { withFileTypes: true })) {
    if (f.isDirectory()) Object.assign(out, loadDir(join(dir, f.name), `${prefix}${f.name}/`));
    else if (f.name.endsWith(".json")) out[prefix + f.name.slice(0, -5)] = JSON.parse(readFileSync(join(dir, f.name), "utf8"));
  }
  return out;
}
const sources = {
  stat: loadDir(join(DATA, "stats")),
  manifest: loadDir(join(DATA, "manifests")),
};

function resolve(kind, ref) {
  const files = sources[kind];
  // Greedy file match: longest file name that prefixes the reference.
  const file = Object.keys(files)
    .filter((name) => ref === name || ref.startsWith(name + "."))
    .sort((a, b) => b.length - a.length)[0];
  if (!file) return undefined;
  let node = files[file];
  const rest = ref.slice(file.length + 1);
  if (rest) {
    for (const key of rest.split(".")) {
      if (node == null) return undefined;
      node = node[key];
    }
  }
  if (node == null || typeof node === "object") return undefined;
  return typeof node === "number" ? node.toLocaleString("en-US") : String(node);
}

// HTML comments are template-side notes (they also document the placeholder
// syntax with literal {{…}} examples) — strip them before scanning so they
// neither leak into the render nor trip the placeholder regex.
const template = readFileSync(join(LAB, "paper", "paper.template.md"), "utf8").replace(
  /<!--[\s\S]*?-->\n?/g,
  "",
);
const missing = [];
const rendered = template.replace(/\{\{(stat|manifest):([^}]+)\}\}/g, (_, kind, ref) => {
  const value = resolve(kind, ref.trim());
  if (value !== undefined) return value;
  missing.push(`${kind}:${ref.trim()}`);
  return `⟨MISSING ${kind}:${ref.trim()}⟩`;
});

const banner = `<!-- RENDERED ${new Date().toISOString()} — do not edit; edit paper.template.md -->\n`;
writeFileSync(join(LAB, "paper", "paper.md"), banner + rendered);

if (missing.length > 0) {
  console.error(`${missing.length} unresolved placeholder(s):`);
  for (const m of missing) console.error(`  - ${m}`);
  if (!draft) {
    console.error("Strict mode: failing. Run the missing pipeline stages, or use --draft.");
    process.exit(1);
  }
}
console.log(`paper/paper.md rendered${missing.length ? ` (draft, ${missing.length} gaps)` : ""}`);
