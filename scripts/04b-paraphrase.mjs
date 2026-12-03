#!/usr/bin/env node
/**
 * Stage 04b — paraphrase a training split with a THIRD model family.
 *
 * The recipe-vs-decision test (E8, decision-lab v2 §2.2): every message in
 * the chosen split is rewritten in other words by a model from neither the
 * generator's nor the auditor's family, options, labels and targets kept.
 * A student whose confidence ladder survives paraphrase learned the
 * decision; one whose ladder collapses learned the generator's house style
 * for each construction class. This is the public-claim gate.
 *
 * Reads:  data/training/soft.<dataset>.<split>.jsonl  (which rows, targets)
 *         data/scenarios/<dataset>-audited.jsonl      (message + roster)
 * Writes: data/training/soft.<dataset>.<split>.para.jsonl — same schema,
 *         prompt re-rendered through lib/student-prompt.mjs with the new
 *         message text, plus `paraphrase: {model, original}`.
 *         data/stats/paraphrase.json, a manifest, and every request under
 *         data/raw/gen-paraphrase/<dataset>/.
 *
 * Same leakage validators as stage 04 (no capability name, no copied
 * five-word span from any roster description), plus: the rewrite must
 * differ from the original (word-set Jaccard below --max-similarity).
 *
 * Usage:
 *   node scripts/04b-paraphrase.mjs --dataset full --split test \
 *     --endpoint http://127.0.0.1:1234/v1 --model <third-family model> --concurrency 4
 *   --dry-run rewrites deterministically without a model (plumbing only).
 */
import { readFileSync, writeFileSync, appendFileSync, mkdirSync, existsSync, rmSync } from "node:fs";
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
const split = flag("split", "test");
// The scenarios behind a tagged export (e.g. fullv2-e2) live under the base dataset name.
const sourceDataset = flag("source-dataset", dataset.replace(/-[a-z0-9]+$/, ""));
const dryRun = args.includes("--dry-run");
const fresh = args.includes("--fresh");
const endpoint = flag("endpoint", process.env.DECISION_LAB_ENDPOINT ?? "http://localhost:11434/v1");
const model = flag("model", process.env.DECISION_LAB_MODEL ?? "");
const apiKey = process.env.DECISION_LAB_API_KEY ?? "";
const concurrency = Math.max(1, Number(flag("concurrency", 1)));
const maxTokens = Number(flag("max-tokens", 1024));
const reasoningEffort = flag("reasoning-effort", "");
const maxSimilarity = Number(flag("max-similarity", 0.7));
const maxRetries = 2;

if (!dryRun && !model) {
  console.error("No model given. Use --model <name> (and --endpoint), or --dry-run.");
  process.exit(1);
}

const softPath = join(LAB, "data", "training", `soft.${dataset}.${split}.jsonl`);
const auditedPath = join(LAB, "data", "scenarios", `${sourceDataset}-audited.jsonl`);
const scenariosPath = existsSync(auditedPath) ? auditedPath : join(LAB, "data", "scenarios", `${sourceDataset}-scenarios.jsonl`);
for (const p of [softPath, scenariosPath]) {
  if (!existsSync(p)) {
    console.error(`Missing ${p} — run the earlier stages first`);
    process.exit(1);
  }
}
const softRows = readFileSync(softPath, "utf8").trim().split("\n").filter(Boolean).map((l) => JSON.parse(l));
const scenarios = new Map(
  readFileSync(scenariosPath, "utf8").trim().split("\n").filter(Boolean).map((l) => {
    const s = JSON.parse(l);
    return [s.scenarioId, s];
  }),
);

const outPath = join(LAB, "data", "training", `soft.${dataset}.${split}.para.jsonl`);
const genDir = join(LAB, "data", "raw", "gen-paraphrase", dataset);
mkdirSync(genDir, { recursive: true });
mkdirSync(join(LAB, "data", "stats"), { recursive: true });
mkdirSync(join(LAB, "data", "manifests"), { recursive: true });
if (fresh && existsSync(outPath)) rmSync(outPath);

const existing = existsSync(outPath)
  ? readFileSync(outPath, "utf8").trim().split("\n").filter(Boolean).map((l) => JSON.parse(l))
  : [];
const done = new Set(existing.map((r) => r.scenarioId));
const incoming = dryRun ? "dry-run" : model;
if (existing.some((r) => r.paraphrase?.model !== incoming)) {
  console.error(`Output already paraphrased by another model; use --fresh to redo with "${incoming}".`);
  process.exit(1);
}

// --- validators: the stage-04 leakage rules, plus "actually rewritten" ---
const norm = (s) => s.toLowerCase().replace(/[^a-z0-9åäö\s]/g, " ").split(/\s+/).filter(Boolean);

function copiedSpan(text, options) {
  const msg = " " + norm(text).join(" ") + " ";
  for (const c of options) {
    const words = norm(c.description);
    for (let i = 0; i + 5 <= words.length; i++) {
      const span = words.slice(i, i + 5).join(" ");
      if (msg.includes(" " + span + " ")) return { capability: c.name, span };
    }
  }
  return null;
}

function jaccard(a, b) {
  const A = new Set(norm(a)), B = new Set(norm(b));
  const inter = [...A].filter((w) => B.has(w)).length;
  const union = new Set([...A, ...B]).size;
  return union === 0 ? 1 : inter / union;
}

function bannedNames(s) {
  const ids = new Set(s.label?.optionIds ?? []);
  return s.options.filter((o) => ids.has(o.id)).map((o) => o.name);
}

function validate(s, parsed) {
  const errors = [];
  const text = parsed?.text;
  if (typeof text !== "string" || text.trim().length < 15 || text.length > 700) {
    errors.push("text must be a string of 15-700 chars");
    return errors;
  }
  const lower = text.toLowerCase();
  for (const nm of bannedNames(s))
    if (lower.includes(nm.toLowerCase())) errors.push(`text must not contain the capability name "${nm}"`);
  const copied = copiedSpan(text, s.options);
  if (copied) errors.push(`text copies the wording of "${copied.capability}" ("…${copied.span}…") — use other words`);
  const sim = jaccard(text, s.message.text);
  if (sim > maxSimilarity) errors.push(`text is too close to the original (word overlap ${sim.toFixed(2)} > ${maxSimilarity}) — rewrite more`);
  return errors;
}

function paraphrasePrompt(s) {
  const lang = s.message.language === "fi" ? "Finnish" : "English";
  return (
    `Rewrite the message below in different words. Keep the same meaning, the same language (${lang}), ` +
    `the same sender voice, and exactly the same level of detail: do not add facts, do not remove facts, ` +
    `do not make a vague message more specific or a specific one vaguer. Use different vocabulary and ` +
    `sentence structure. Do not mention any of these service names: ${JSON.stringify(s.options.map((o) => o.name))}.\n\n` +
    `Message:\n"${s.message.text}"\n\n` +
    `Respond with ONLY a JSON object, no markdown fences:\n{"text": "<rewritten message>"}`
  );
}

function extractJson(raw, check) {
  const candidates = [raw.trim()];
  const fences = [...raw.matchAll(/```(?:json)?\s*([\s\S]*?)```/g)];
  if (fences.length) candidates.push(fences.at(-1)[1].trim());
  if (raw.includes("{")) candidates.push(raw.slice(raw.indexOf("{"), raw.lastIndexOf("}") + 1));
  let best = null;
  for (const text of candidates) {
    try {
      const parsed = JSON.parse(text);
      const errors = check(parsed);
      if (errors.length === 0) return { parsed, errors };
      best ??= { parsed, errors };
    } catch {
      /* next */
    }
  }
  return best ?? { parsed: null, errors: ["no parseable JSON object found in response"] };
}

async function callLlm(s, attempt, prev) {
  const messages = [{ role: "user", content: paraphrasePrompt(s) }];
  if (prev)
    messages.push(
      { role: "assistant", content: prev.raw },
      { role: "user", content: `That was invalid: ${prev.errors.join("; ")}. Respond again with ONLY the corrected JSON object.` },
    );
  const res = await fetch(`${endpoint.replace(/\/$/, "")}/chat/completions`, {
    method: "POST",
    headers: { "Content-Type": "application/json", ...(apiKey ? { Authorization: `Bearer ${apiKey}` } : {}) },
    body: JSON.stringify({
      model,
      messages,
      temperature: 0.7,
      max_tokens: maxTokens,
      ...(reasoningEffort ? { reasoning_effort: reasoningEffort } : {}),
    }),
  });
  if (!res.ok) throw new Error(`LLM endpoint HTTP ${res.status}: ${(await res.text()).slice(0, 200)}`);
  const body = await res.json();
  const choice = body.choices?.[0];
  const raw = choice?.message?.content ?? "";
  const { parsed, errors } = extractJson(raw, (x) => validate(s, x));
  if (errors.length > 0 && choice?.finish_reason === "length")
    errors.unshift(`response truncated at max_tokens=${maxTokens} — raise --max-tokens`);
  return { raw, parsed, errors, attempt };
}

// Plumbing-only rewrite: reverse the word order of every sentence, keeping
// punctuation. Passes the validators, means nothing, runs without a model.
function dryRunText(text) {
  return text
    .split(/(?<=[.!?])\s+/)
    .map((sentence) => {
      const m = sentence.match(/^(.*?)([.!?]*)$/);
      return m[1].split(/\s+/).reverse().join(" ") + m[2];
    })
    .join(" ");
}

const t0 = Date.now();
let written = 0, failed = 0, retried = 0;
const similarities = [];

async function processRow(row) {
  const s = scenarios.get(row.scenarioId);
  if (!s) {
    failed++;
    console.warn(`${row.scenarioId}: not in ${scenariosPath}`);
    return;
  }
  let text;
  if (dryRun) {
    text = dryRunText(s.message.text);
  } else {
    const attempts = [];
    let result = null;
    for (let attempt = 0; attempt <= maxRetries; attempt++) {
      const prev = attempts.at(-1);
      try {
        result = await callLlm(s, attempt, prev && { raw: prev.raw, errors: prev.errors });
      } catch (err) {
        result = { raw: "", parsed: null, errors: [String(err?.message ?? err)], attempt };
      }
      attempts.push(result);
      if (result.errors.length === 0) break;
      retried++;
    }
    writeFileSync(
      join(genDir, `${s.scenarioId}.json`),
      JSON.stringify({ scenarioId: s.scenarioId, model, prompt: paraphrasePrompt(s), attempts, at: new Date().toISOString() }, null, 2),
    );
    if (result.errors.length > 0) {
      failed++;
      console.warn(`${s.scenarioId}: failed after ${attempts.length} attempt(s): ${result.errors.join("; ")}`);
      return;
    }
    text = result.parsed.text.trim();
  }
  similarities.push(jaccard(text, s.message.text));
  const rendered = studentPrompt({ ...s, message: { ...s.message, text } });
  appendFileSync(
    outPath,
    JSON.stringify({ ...row, prompt: rendered, paraphrase: { model: incoming, original: s.message.text } }) + "\n",
  );
  written++;
  if (written % 50 === 0) console.log(`${written} paraphrased…`);
}

const pending = softRows.filter((r) => !done.has(r.scenarioId));
let cursor = 0;
await Promise.all(
  Array.from({ length: Math.min(concurrency, Math.max(1, pending.length)) }, async () => {
    for (;;) {
      const i = cursor++;
      if (i >= pending.length) return;
      await processRow(pending[i]);
    }
  }),
);

const all = existsSync(outPath)
  ? readFileSync(outPath, "utf8").trim().split("\n").filter(Boolean).map((l) => JSON.parse(l))
  : [];
const stats = {
  stage: "04b-paraphrase",
  dataset,
  split,
  model: incoming,
  source: softPath.replace(LAB + "/", ""),
  total: all.length,
  writtenThisRun: written,
  failedThisRun: failed,
  retriesThisRun: retried,
  meanWordOverlapThisRun: similarities.length
    ? Number((similarities.reduce((a, b) => a + b, 0) / similarities.length).toFixed(3))
    : null,
  maxSimilarity,
  generatedAt: new Date().toISOString(),
};
writeFileSync(join(LAB, "data", "stats", "paraphrase.json"), JSON.stringify(stats, null, 2));
writeFileSync(
  join(LAB, "data", "manifests", `04b-paraphrase.${dataset}.${split}.json`),
  JSON.stringify({ ...stats, durationMs: Date.now() - t0 }, null, 2),
);
console.log(
  `${written} paraphrased this run (${all.length} total, ${failed} failed, ${retried} retries)` +
    (stats.meanWordOverlapThisRun !== null ? ` | mean word overlap with original ${stats.meanWordOverlapThisRun}` : "") +
    `\n-> ${outPath}`,
);
if (pending.length > 0 && failed > pending.length * 0.1) process.exit(1);
