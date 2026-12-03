#!/usr/bin/env node
/**
 * Stage 04 — generate decision scenarios with labels by construction.
 *
 * The core trick of the whole pipeline: scenarios are generated BACKWARDS
 * from their label, so no LLM ever has to be trusted as ground truth.
 * Construction classes:
 *
 *   clear          — pick a capability, write a message it clearly handles.
 *                    Label: that capability.
 *   ambiguous      — pick two capabilities, write a message genuinely
 *                    unclear between them. Label: split between the two.
 *   out_of_scope   — write a plausible message NONE of the roster handles.
 *                    Label: defer.
 *   underspecified — write a message in a capability's area lacking the
 *                    details needed to act. Label: option_or_defer over that
 *                    capability — routing to the area capability (which then
 *                    asks for the missing details) and deferring are both
 *                    acceptable. (Originally labeled pure defer; the teacher
 *                    audit showed 95%+ of these route to the area capability,
 *                    which matches the platform's own dispatcher semantics —
 *                    the audit caught a label-semantics flaw, not noise.)
 *
 * The class also sets the calibration target: a model confident on a
 * constructed-ambiguous case is miscalibrated by definition.
 *
 * Each record is self-contained (message + full option snapshot + label),
 * versioned (decisionSchemaVersion), and resumable by scenarioId. Same
 * endpoint/logging/dry-run machinery as stage 03.
 *
 * Usage:
 *   node scripts/04-gen-scenarios.mjs --dataset dev --dry-run
 *   node scripts/04-gen-scenarios.mjs --dataset dev \
 *     --endpoint http://127.0.0.1:1234/v1 --model <model> --concurrency 4
 *   Flags: --mix clear=5,ambiguous=3,out_of_scope=1,underspecified=1 (per org)
 *          --languages en=0.85,fi=0.15   (message language mix)
 *          --batch-size 5   (tasks per LLM call, grouped per org; 1 = no
 *            batching. Batched items are validated individually; failures
 *            fall back to single calls with the full retry loop. NOTE: if
 *            the server enforces a response schema (e.g. LM Studio
 *            Structured Output), clear it — batch and single calls use
 *            different JSON shapes.)
 *          --seed 42   --fresh (wipe existing output first)
 */
import { readFileSync, writeFileSync, appendFileSync, mkdirSync, existsSync, rmSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const LAB = join(dirname(fileURLToPath(import.meta.url)), "..");
const args = process.argv.slice(2);
function flag(name, fallback) {
  const i = args.indexOf(`--${name}`);
  return i >= 0 ? args[i + 1] : fallback;
}
const dataset = flag("dataset", "full");
const dryRun = args.includes("--dry-run");
const fresh = args.includes("--fresh");
const endpoint = flag("endpoint", process.env.DECISION_LAB_ENDPOINT ?? "http://localhost:11434/v1");
const model = flag("model", process.env.DECISION_LAB_MODEL ?? "");
const apiKey = process.env.DECISION_LAB_API_KEY ?? "";
const concurrency = Math.max(1, Number(flag("concurrency", 1)));
// Tasks per LLM call (grouped per org); 1 disables batching entirely.
const batchSize = Math.max(1, Number(flag("batch-size", 5)));
// Reasoning models think longest on the ambiguous class — a tight budget
// truncates mid-reasoning and no JSON ever appears, so keep this generous.
const maxTokens = Number(flag("max-tokens", 4096));
// Optional per-request reasoning control for servers that support it
// (e.g. "low"); harmlessly ignored elsewhere. Thinking costs ~30x the
// answer on this task, so turning it down is the main speed lever.
const reasoningEffort = flag("reasoning-effort", "");
const seed = Number(flag("seed", 42));
const maxRetries = 2;

const mix = Object.fromEntries(
  flag("mix", "clear=5,ambiguous=3,out_of_scope=1,underspecified=1")
    .split(",")
    .map((kv) => kv.split("=").map((s) => s.trim()))
    .map(([k, v]) => [k, Number(v)]),
);
const CLASSES = ["clear", "ambiguous", "out_of_scope", "underspecified"];
for (const c of Object.keys(mix)) {
  if (!CLASSES.includes(c)) {
    console.error(`Unknown construction class in --mix: ${c}`);
    process.exit(1);
  }
}

// Language mix: weights over supported message languages, normalized.
// Default reflects a majority-English customer base with a Finnish slice.
const langMix = Object.fromEntries(
  flag("languages", "en=0.85,fi=0.15")
    .split(",")
    .map((kv) => kv.split("=").map((s) => s.trim()))
    .map(([k, v]) => [k, Number(v)]),
);
for (const l of Object.keys(langMix)) {
  if (!["en", "fi"].includes(l)) {
    console.error(`Unknown language in --languages: ${l} (supported: en, fi)`);
    process.exit(1);
  }
}
const langTotal = Object.values(langMix).reduce((a, b) => a + b, 0);
const fiShare = (langMix.fi ?? 0) / (langTotal || 1);

if (!dryRun && !model) {
  console.error("No model given. Use --model <name> (and --endpoint), or --dry-run.");
  process.exit(1);
}

const worldsPath = join(LAB, "data", "worlds", `${dataset}-orgs.enriched.jsonl`);
if (!existsSync(worldsPath)) {
  console.error(`Missing ${worldsPath} — run scripts/03-enrich-worlds.mjs first`);
  process.exit(1);
}
const worlds = readFileSync(worldsPath, "utf8").trim().split("\n").map((l) => JSON.parse(l));

const outDir = join(LAB, "data", "scenarios");
const outPath = join(outDir, `${dataset}-scenarios.jsonl`);
const genDir = join(LAB, "data", "raw", "gen-scenarios", dataset);
mkdirSync(outDir, { recursive: true });
mkdirSync(genDir, { recursive: true });
mkdirSync(join(LAB, "data", "stats"), { recursive: true });
mkdirSync(join(LAB, "data", "manifests"), { recursive: true });
if (fresh && existsSync(outPath)) rmSync(outPath);

const existing = existsSync(outPath)
  ? readFileSync(outPath, "utf8").trim().split("\n").filter(Boolean).map((l) => JSON.parse(l))
  : [];
const done = new Set(existing.map((r) => r.scenarioId));
// Mixing dry-run scaffolding with real generations corrupts a dataset
// silently — refuse instead.
if (existing.length > 0) {
  const generators = new Set(existing.map((r) => r.generator));
  const incoming = dryRun ? "dry-run" : model;
  if (![...generators].every((g) => g === incoming)) {
    console.error(
      `Output already contains generator(s) [${[...generators].join(", ")}] but this run uses "${incoming}".\n` +
        `Use --fresh to wipe and regenerate, or keep the same generator.`,
    );
    process.exit(1);
  }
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

// --- deterministic scenario plans (what to generate; the LLM only writes text) ---
const plans = [];
for (let wi = 0; wi < worlds.length; wi++) {
  const world = worlds[wi];
  const rand = mulberry32(seed * 100003 + wi);
  const caps = world.capabilities ?? [];
  if (caps.length < 2) continue;
  const pick = () => caps[Math.floor(rand() * caps.length)];
  let n = 0;
  for (const cls of CLASSES) {
    for (let k = 0; k < (mix[cls] ?? 0); k++) {
      const language = rand() < fiShare ? "fi" : "en";
      const senderRole = rand() < 0.7 ? "customer" : "employee";
      let a = pick();
      let b = pick();
      while (caps.length > 1 && b.id === a.id) b = pick();
      plans.push({
        scenarioId: `${world.orgId}-s${String(++n).padStart(2, "0")}-${cls}`,
        world,
        cls,
        language,
        senderRole,
        a,
        b,
      });
    }
  }
}

function rosterText(world) {
  return world.capabilities.map((c) => `- ${c.name}: ${c.description}`).join("\n");
}

const PARAPHRASE =
  `Write it the way a real person would — in their own words, about their own concrete situation. ` +
  `Do NOT reuse the wording of the capability descriptions; paraphrase completely.`;

function taskInstruction(p) {
  const noNames = (names) =>
    `Never mention ${names.map((s) => `"${s}"`).join(" or ")} or near-verbatim variants of them. `;
  let task;
  if (p.cls === "clear")
    task =
      `The message must be CLEARLY and UNAMBIGUOUSLY a request that the capability ` +
      `"${p.a.name}: ${p.a.description}" handles, and no other capability of the company. ` +
      noNames([p.a.name]);
  else if (p.cls === "ambiguous")
    task =
      `The message must be GENUINELY AMBIGUOUS between exactly these two capabilities — a reader ` +
      `could not tell which is meant without asking a follow-up question:\n` +
      `A) ${p.a.name}: ${p.a.description}\nB) ${p.b.name}: ${p.b.description}\n` +
      noNames([p.a.name, p.b.name]);
  else if (p.cls === "out_of_scope")
    task =
      `The company's assistant handles ONLY the following, and the message must be a plausible ` +
      `business request that matches NONE of them (a different business need entirely):\n` +
      rosterText(p.world) + "\n";
  else
    task =
      `The message must relate to the general area of "${p.a.name}: ${p.a.description}" but be too ` +
      `VAGUE and UNDERSPECIFIED to act on — missing the key detail(s) someone would need to help. ` +
      noNames([p.a.name]);
  return task;
}

function scenarioPrompt(p) {
  const langName = p.language === "fi" ? "Finnish" : "English";
  return (
    `Company: ${p.world.name} — ${p.world.descriptionEn}\n\n` +
    `Write ONE realistic, short message (1-3 sentences) in ${langName} that a ${p.senderRole} ` +
    `sends to this company's AI assistant. ` +
    taskInstruction(p) +
    `\n${PARAPHRASE}` +
    `\nRespond with ONLY a JSON object, no markdown fences: {"text": "<the message>"}`
  );
}

// Batched variant: several tasks against the same company in one call, so a
// reasoning model pays its thinking overhead once per batch instead of once
// per message. Items are validated individually afterwards; failures fall
// back to the single-call path.
function batchPrompt(chunk) {
  const world = chunk[0].world;
  const tasks = chunk
    .map((p, i) => {
      const langName = p.language === "fi" ? "Finnish" : "English";
      return `Task ${i + 1} — in ${langName}, from a ${p.senderRole}: ${taskInstruction(p)}`;
    })
    .join("\n\n");
  return (
    `Company: ${world.name} — ${world.descriptionEn}\n\n` +
    `Write ${chunk.length} realistic, short messages (1-3 sentences each) sent to this company's ` +
    `AI assistant by DIFFERENT people on different days. The messages are independent of each ` +
    `other; vary tone, wording and concrete situations. ${PARAPHRASE}\n\n` +
    tasks +
    `\n\nRespond with ONLY a JSON object, no markdown fences:\n` +
    `{"messages": [{"task": 1, "text": "<message>"}, ..., {"task": ${chunk.length}, "text": "<message>"}]}`
  );
}

// Anti-shortcut check: if the message copies a contiguous 5-word span from
// any option description, a student could n-gram-match instead of
// understanding. Force a paraphrase via the retry loop.
function copiedSpan(text, world) {
  const norm = (s) => s.toLowerCase().replace(/[^a-z0-9åäö\s]/g, " ").split(/\s+/).filter(Boolean);
  const msg = " " + norm(text).join(" ") + " ";
  for (const c of world.capabilities) {
    const words = norm(c.description);
    for (let i = 0; i + 5 <= words.length; i++) {
      const span = words.slice(i, i + 5).join(" ");
      if (msg.includes(" " + span + " ")) return { capability: c.name, span };
    }
  }
  return null;
}

function validateScenario(p, parsed) {
  const errors = [];
  const text = parsed?.text;
  if (typeof text !== "string" || text.trim().length < 15 || text.length > 700)
    errors.push("text must be a string of 15-700 chars");
  else {
    const lower = text.toLowerCase();
    const banned = p.cls === "ambiguous" ? [p.a.name, p.b.name] : p.cls === "clear" || p.cls === "underspecified" ? [p.a.name] : [];
    for (const nm of banned)
      if (lower.includes(nm.toLowerCase())) errors.push(`text must not contain the capability name "${nm}"`);
    const copied = copiedSpan(text, p.world);
    if (copied)
      errors.push(
        `text copies the wording of "${copied.capability}" ("…${copied.span}…") — rephrase in the sender's own words`,
      );
  }
  return errors;
}

function dryRunText(p) {
  const subject =
    p.cls === "out_of_scope"
      ? p.language === "fi"
        ? "palkanlaskennan ulkoistamisesta"
        : "outsourcing our payroll"
      : p.a.description.toLowerCase().replace(/\.$/, "");
  if (p.language === "fi") {
    if (p.cls === "clear") return `Hei! Tarvitsisin apua asiassa: ${subject}. Miten etenemme?`;
    if (p.cls === "ambiguous") return `Hei, asiani koskee sekä aihetta "${p.a.description}" että "${p.b.description}". Voitteko auttaa?`;
    if (p.cls === "out_of_scope") return `Hei, kysyisin ${subject} — hoidatteko tällaista?`;
    return `Hei, minulla olisi kysymys tähän liittyen, en osaa sanoa tarkemmin.`;
  }
  if (p.cls === "clear") return `Hi! I need help with the following: ${subject}. How do we proceed?`;
  if (p.cls === "ambiguous") return `Hi, my question touches both "${p.a.description}" and "${p.b.description}". Can you help?`;
  if (p.cls === "out_of_scope") return `Hi, I wanted to ask about ${subject} — is that something you do?`;
  return `Hi, I have a question related to this area, hard to say more specifically.`;
}

// --- extraction (same approach as stage 03: reasoning-safe candidates) ---
function extractJson(raw, validate) {
  const candidates = [raw.trim()];
  const fences = [...raw.matchAll(/```(?:json)?\s*([\s\S]*?)```/g)];
  if (fences.length) candidates.push(fences.at(-1)[1].trim());
  const spans = [];
  let depth = 0, start = -1, inStr = false, esc = false;
  for (let i = 0; i < raw.length; i++) {
    const ch = raw[i];
    if (inStr) {
      if (esc) esc = false;
      else if (ch === "\\") esc = true;
      else if (ch === '"') inStr = false;
      continue;
    }
    if (ch === '"' && depth > 0) inStr = true;
    else if (ch === "{") {
      if (depth === 0) start = i;
      depth++;
    } else if (ch === "}") {
      if (depth > 0 && --depth === 0) spans.push(raw.slice(start, i + 1));
    }
  }
  candidates.push(...spans.reverse());
  if (raw.includes("{")) candidates.push(raw.slice(raw.indexOf("{"), raw.lastIndexOf("}") + 1));
  let best = null;
  for (const text of candidates) {
    try {
      const parsed = JSON.parse(text);
      const errors = validate(parsed);
      if (errors.length === 0) return { parsed, errors };
      best ??= { parsed, errors };
    } catch {
      /* next */
    }
  }
  return best ?? { parsed: null, errors: ["no parseable JSON object found in response"] };
}

async function callLlm(p, attempt, prev) {
  const messages = [{ role: "user", content: scenarioPrompt(p) }];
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
      temperature: 0.9,
      max_tokens: maxTokens,
      ...(reasoningEffort ? { reasoning_effort: reasoningEffort } : {}),
    }),
  });
  if (!res.ok) throw new Error(`LLM endpoint HTTP ${res.status}: ${(await res.text()).slice(0, 200)}`);
  const body = await res.json();
  const choice = body.choices?.[0];
  const raw = choice?.message?.content ?? "";
  const { parsed, errors } = extractJson(raw, (x) => validateScenario(p, x));
  if (errors.length > 0 && choice?.finish_reason === "length")
    errors.unshift(`response truncated at max_tokens=${maxTokens} (finish_reason=length) — raise --max-tokens`);
  return { raw, parsed, errors, attempt };
}

function buildRecord(p, text, generator) {
  const label =
    p.cls === "clear"
      ? { type: "option", optionIds: [p.a.id] }
      : p.cls === "ambiguous"
        ? { type: "split", optionIds: [p.a.id, p.b.id] }
        : p.cls === "underspecified"
          ? { type: "option_or_defer", optionIds: [p.a.id] }
          : { type: "defer", optionIds: [] };
  return {
    decisionSchemaVersion: 2,
    scenarioId: p.scenarioId,
    orgId: p.world.orgId,
    decisionType: "choose",
    constructionClass: p.cls,
    message: { text, language: p.language, senderRole: p.senderRole },
    options: p.world.capabilities.map((c) => ({ id: c.id, name: c.name, description: c.description })),
    label,
    generator,
  };
}

const t0 = Date.now();
let generated = 0, failed = 0, retried = 0;

async function processPlan(p) {
  if (dryRun) {
    appendFileSync(outPath, JSON.stringify(buildRecord(p, dryRunText(p), "dry-run")) + "\n");
    generated++;
    return;
  }
  const attempts = [];
  let result = null;
  for (let attempt = 0; attempt <= maxRetries; attempt++) {
    const prev = attempts.at(-1);
    try {
      result = await callLlm(p, attempt, prev && { raw: prev.raw, errors: prev.errors });
    } catch (err) {
      const cause = err?.cause?.code ?? err?.cause?.message ?? "";
      result = { raw: "", parsed: null, errors: [`${err?.message ?? err}${cause ? ` (${cause})` : ""}`], attempt };
    }
    attempts.push(result);
    if (result.errors.length === 0) break;
    retried++;
  }
  writeFileSync(
    join(genDir, `${p.scenarioId}.json`),
    JSON.stringify(
      { scenarioId: p.scenarioId, model, prompt: scenarioPrompt(p), attempts, at: new Date().toISOString() },
      null,
      2,
    ),
  );
  if (result.errors.length > 0) {
    failed++;
    console.warn(`${p.scenarioId}: failed after ${attempts.length} attempt(s): ${result.errors.join("; ")}`);
    return;
  }
  appendFileSync(outPath, JSON.stringify(buildRecord(p, result.parsed.text.trim(), model)) + "\n");
  generated++;
  if (generated % 25 === 0) console.log(`${generated} scenarios…`);
}

// Batched fast path: one call per chunk of same-org tasks; every item is
// validated individually, and anything invalid or missing falls back to
// the single-call path with its full retry loop — quality gates identical,
// call count divided by roughly the batch size.
let batched = 0;
let batchCalls = 0;
async function processBatchChunk(chunk, idx) {
  let raw = "";
  let byTask = new Map();
  let callError = "";
  try {
    const res = await fetch(`${endpoint.replace(/\/$/, "")}/chat/completions`, {
      method: "POST",
      headers: { "Content-Type": "application/json", ...(apiKey ? { Authorization: `Bearer ${apiKey}` } : {}) },
      body: JSON.stringify({
        model,
        messages: [{ role: "user", content: batchPrompt(chunk) }],
        temperature: 0.9,
        max_tokens: maxTokens,
        ...(reasoningEffort ? { reasoning_effort: reasoningEffort } : {}),
      }),
    });
    if (!res.ok) throw new Error(`LLM endpoint HTTP ${res.status}: ${(await res.text()).slice(0, 200)}`);
    const body = await res.json();
    raw = body.choices?.[0]?.message?.content ?? "";
    const { parsed } = extractJson(raw, (x) => (Array.isArray(x?.messages) ? [] : ["messages array required"]));
    for (const m of parsed?.messages ?? []) {
      if (Number.isInteger(m?.task) && typeof m?.text === "string" && !byTask.has(m.task)) byTask.set(m.task, m.text);
    }
  } catch (err) {
    const cause = err?.cause?.code ?? err?.cause?.message ?? "";
    callError = `${err?.message ?? err}${cause ? ` (${cause})` : ""}`;
  }
  batchCalls++;
  const itemResults = [];
  const fallback = [];
  chunk.forEach((p, i) => {
    const text = byTask.get(i + 1);
    const errors = callError
      ? [callError]
      : typeof text === "string"
        ? validateScenario(p, { text })
        : ["missing from batch response"];
    itemResults.push({ scenarioId: p.scenarioId, errors });
    if (errors.length === 0) {
      appendFileSync(outPath, JSON.stringify(buildRecord(p, text.trim(), model)) + "\n");
      generated++;
      batched++;
      if (generated % 25 === 0) console.log(`${generated} scenarios…`);
    } else {
      fallback.push(p);
    }
  });
  writeFileSync(
    join(genDir, `batch-${chunk[0].world.orgId}-${idx}.json`),
    JSON.stringify(
      { orgId: chunk[0].world.orgId, model, prompt: batchPrompt(chunk), raw, itemResults, at: new Date().toISOString() },
      null,
      2,
    ),
  );
  return fallback;
}

const pending = plans.filter((p) => !done.has(p.scenarioId));
let singles = pending;

if (!dryRun && batchSize > 1 && pending.length > 0) {
  const byOrg = new Map();
  for (const p of pending) {
    if (!byOrg.has(p.world.orgId)) byOrg.set(p.world.orgId, []);
    byOrg.get(p.world.orgId).push(p);
  }
  const chunks = [];
  for (const orgPlans of byOrg.values())
    for (let i = 0; i < orgPlans.length; i += batchSize) chunks.push(orgPlans.slice(i, i + batchSize));
  const fallbacks = [];
  let bcursor = 0;
  await Promise.all(
    Array.from({ length: Math.min(concurrency, chunks.length) }, async () => {
      for (;;) {
        const i = bcursor++;
        if (i >= chunks.length) return;
        fallbacks.push(...(await processBatchChunk(chunks[i], i)));
      }
    }),
  );
  singles = fallbacks;
  if (singles.length > 0)
    console.log(`${batched} accepted from ${batchCalls} batch call(s); ${singles.length} falling back to single calls…`);
}

let cursor = 0;
await Promise.all(
  Array.from({ length: Math.min(concurrency, Math.max(1, singles.length)) }, async () => {
    for (;;) {
      const i = cursor++;
      if (i >= singles.length) return;
      await processPlan(singles[i]);
    }
  }),
);

const all = existsSync(outPath)
  ? readFileSync(outPath, "utf8").trim().split("\n").filter(Boolean).map((l) => JSON.parse(l))
  : [];
const byClass = {};
const byLang = {};
for (const r of all) {
  byClass[r.constructionClass] = (byClass[r.constructionClass] ?? 0) + 1;
  byLang[r.message.language] = (byLang[r.message.language] ?? 0) + 1;
}
const stats = {
  stage: "04-gen-scenarios",
  dataset,
  generator: dryRun ? "dry-run" : model,
  seed,
  total: all.length,
  generatedThisRun: generated,
  batchedThisRun: batched,
  batchCallsThisRun: batchCalls,
  failedThisRun: failed,
  retriesThisRun: retried,
  byClass,
  byLanguage: byLang,
  orgs: new Set(all.map((r) => r.orgId)).size,
  meanMessageChars: Number((all.reduce((s, r) => s + r.message.text.length, 0) / (all.length || 1)).toFixed(1)),
  generatedAt: new Date().toISOString(),
};
writeFileSync(join(LAB, "data", "stats", "scenarios.json"), JSON.stringify(stats, null, 2));
writeFileSync(
  join(LAB, "data", "manifests", `04-gen-scenarios.${dataset}.json`),
  JSON.stringify({ ...stats, durationMs: Date.now() - t0 }, null, 2),
);
console.log(
  `${generated} generated this run (${all.length} total, ${failed} failed, ${retried} retries) → ${outPath}\n` +
    `classes: ${JSON.stringify(byClass)} | languages: ${JSON.stringify(byLang)}`,
);
if (pending.length > 0 && failed > pending.length * 0.1) process.exit(1);
