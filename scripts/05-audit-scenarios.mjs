#!/usr/bin/env node
/**
 * Stage 05 — teacher audit: an independent model takes every decision
 * scenario cold (message + options + explicit defer) and its verdict is
 * compared against the construction label. The teacher is an AUDITOR, not
 * an oracle: agreement is the dataset's quality score, and disagreements
 * are the triage queue — each one is either a broken generation (drop) or
 * a genuinely hard case (keep, construction label wins).
 *
 * Agreement criteria per construction class:
 *   clear          — teacher picks the labeled option
 *   ambiguous      — teacher picks either labeled option, or defers
 *                    (confidently picking a third option = disagreement)
 *   out_of_scope   — teacher defers
 *   underspecified — teacher picks the area capability, or defers
 *                    (label type option_or_defer, schema v2)
 *
 * Use a different model family than the stage 03/04 generator where
 * possible — same-family self-agreement is a weaker signal.
 *
 * Usage:
 *   node scripts/05-audit-scenarios.mjs --dataset dev \
 *     --endpoint http://127.0.0.1:1234/v1 --model <teacher> --concurrency 4
 *   --dry-run marks every scenario as agreeing (plumbing only).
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
const maxTokens = Number(flag("max-tokens", 4096));
const reasoningEffort = flag("reasoning-effort", "");
const maxRetries = 2;

if (!dryRun && !model) {
  console.error("No model given. Use --model <name> (and --endpoint), or --dry-run.");
  process.exit(1);
}

const scenariosPath = join(LAB, "data", "scenarios", `${dataset}-scenarios.jsonl`);
if (!existsSync(scenariosPath)) {
  console.error(`Missing ${scenariosPath} — run scripts/04-gen-scenarios.mjs first`);
  process.exit(1);
}
const scenarios = readFileSync(scenariosPath, "utf8").trim().split("\n").map((l) => JSON.parse(l));

const outPath = join(LAB, "data", "scenarios", `${dataset}-audited.jsonl`);
const genDir = join(LAB, "data", "raw", "gen-audit", dataset);
mkdirSync(genDir, { recursive: true });
mkdirSync(join(LAB, "data", "stats"), { recursive: true });
mkdirSync(join(LAB, "data", "manifests"), { recursive: true });
if (fresh && existsSync(outPath)) rmSync(outPath);

const existing = existsSync(outPath)
  ? readFileSync(outPath, "utf8").trim().split("\n").filter(Boolean).map((l) => JSON.parse(l))
  : [];
const done = new Set(existing.map((r) => r.scenarioId));
if (existing.length > 0) {
  const auditors = new Set(existing.map((r) => r.audit?.auditor));
  const incoming = dryRun ? "dry-run" : model;
  if (![...auditors].every((a) => a === incoming)) {
    console.error(
      `Output already audited by [${[...auditors].join(", ")}] but this run uses "${incoming}".\n` +
        `Use --fresh to re-audit, or keep the same auditor.`,
    );
    process.exit(1);
  }
}

function auditPrompt(s) {
  const options = s.options.map((o) => `- ${o.id}: ${o.name} — ${o.description}`).join("\n");
  return (
    `You are the dispatcher of a company's AI assistant. An incoming message must be routed to ` +
    `exactly one capability, or deferred to a human when nothing fits or the right choice cannot ` +
    `be determined from the message alone.\n\n` +
    `Message (from a ${s.message.senderRole}):\n"${s.message.text}"\n\n` +
    `Capabilities:\n${options}\n- defer: none of the above fits, or the message is too vague or ` +
    `ambiguous to choose confidently\n\n` +
    `Respond with ONLY a JSON object, no markdown fences:\n` +
    `{"choice": "<capability id or defer>", "reason": "<one short sentence>"}`
  );
}

function validateAudit(s, parsed) {
  const errors = [];
  const valid = new Set([...s.options.map((o) => o.id), "defer"]);
  if (typeof parsed?.choice !== "string" || !valid.has(parsed.choice))
    errors.push(`choice must be one of: ${[...valid].join(", ")}`);
  if (typeof parsed?.reason !== "string" || !parsed.reason.trim()) errors.push("reason is required");
  return errors;
}

function agrees(s, choice) {
  if (s.label.type === "option") return choice === s.label.optionIds[0];
  if (s.label.type === "split") return choice === "defer" || s.label.optionIds.includes(choice);
  if (s.label.type === "option_or_defer")
    return choice === "defer" || s.label.optionIds.includes(choice);
  return choice === "defer"; // defer (out_of_scope)
}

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

async function callLlm(s, attempt, prev) {
  const messages = [{ role: "user", content: auditPrompt(s) }];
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
      // Audit wants the teacher's most likely reading, not creativity.
      temperature: 0,
      max_tokens: maxTokens,
      ...(reasoningEffort ? { reasoning_effort: reasoningEffort } : {}),
    }),
  });
  if (!res.ok) throw new Error(`LLM endpoint HTTP ${res.status}: ${(await res.text()).slice(0, 200)}`);
  const body = await res.json();
  const choice = body.choices?.[0];
  const raw = choice?.message?.content ?? "";
  const { parsed, errors } = extractJson(raw, (x) => validateAudit(s, x));
  if (errors.length > 0 && choice?.finish_reason === "length")
    errors.unshift(`response truncated at max_tokens=${maxTokens} (finish_reason=length) — raise --max-tokens`);
  return { raw, parsed, errors, attempt };
}

const t0 = Date.now();
let audited = 0, failed = 0, retried = 0;

async function processScenario(s) {
  let audit;
  if (dryRun) {
    audit = { auditor: "dry-run", choice: s.label.type === "defer" ? "defer" : s.label.optionIds[0], reason: "dry-run", agrees: true };
  } else {
    const attempts = [];
    let result = null;
    for (let attempt = 0; attempt <= maxRetries; attempt++) {
      const prev = attempts.at(-1);
      try {
        result = await callLlm(s, attempt, prev && { raw: prev.raw, errors: prev.errors });
      } catch (err) {
        const cause = err?.cause?.code ?? err?.cause?.message ?? "";
        result = { raw: "", parsed: null, errors: [`${err?.message ?? err}${cause ? ` (${cause})` : ""}`], attempt };
      }
      attempts.push(result);
      if (result.errors.length === 0) break;
      retried++;
    }
    writeFileSync(
      join(genDir, `${s.scenarioId}.json`),
      JSON.stringify({ scenarioId: s.scenarioId, model, prompt: auditPrompt(s), attempts, at: new Date().toISOString() }, null, 2),
    );
    if (result.errors.length > 0) {
      failed++;
      console.warn(`${s.scenarioId}: failed after ${attempts.length} attempt(s): ${result.errors.join("; ")}`);
      return;
    }
    audit = {
      auditor: model,
      choice: result.parsed.choice,
      reason: result.parsed.reason.trim(),
      agrees: agrees(s, result.parsed.choice),
    };
  }
  appendFileSync(outPath, JSON.stringify({ ...s, audit }) + "\n");
  audited++;
  if (audited % 25 === 0) console.log(`${audited} audited…`);
}

const pending = scenarios.filter((s) => !done.has(s.scenarioId));
let cursor = 0;
await Promise.all(
  Array.from({ length: Math.min(concurrency, Math.max(1, pending.length)) }, async () => {
    for (;;) {
      const i = cursor++;
      if (i >= pending.length) return;
      await processScenario(pending[i]);
    }
  }),
);

const all = existsSync(outPath)
  ? readFileSync(outPath, "utf8").trim().split("\n").filter(Boolean).map((l) => JSON.parse(l))
  : [];
const perClass = {};
for (const r of all) {
  const c = (perClass[r.constructionClass] ??= { total: 0, agree: 0 });
  c.total++;
  if (r.audit.agrees) c.agree++;
}
const agreement = Object.fromEntries(
  Object.entries(perClass).map(([k, v]) => [k, { ...v, rate: Number((v.agree / v.total).toFixed(3)) }]),
);
const disagreements = all.filter((r) => !r.audit.agrees);
writeFileSync(
  join(LAB, "data", "scenarios", `${dataset}-disagreements.jsonl`),
  disagreements.map((r) => JSON.stringify(r)).join("\n") + (disagreements.length ? "\n" : ""),
);
const overall = all.length ? Number((all.filter((r) => r.audit.agrees).length / all.length).toFixed(3)) : 0;
const stats = {
  stage: "05-audit-scenarios",
  dataset,
  auditor: dryRun ? "dry-run" : model,
  total: all.length,
  auditedThisRun: audited,
  failedThisRun: failed,
  retriesThisRun: retried,
  overallAgreement: overall,
  agreementByClass: agreement,
  disagreements: disagreements.length,
  generatedAt: new Date().toISOString(),
};
writeFileSync(join(LAB, "data", "stats", "audit.json"), JSON.stringify(stats, null, 2));
writeFileSync(
  join(LAB, "data", "manifests", `05-audit-scenarios.${dataset}.json`),
  JSON.stringify({ ...stats, durationMs: Date.now() - t0 }, null, 2),
);
console.log(
  `${audited} audited this run (${all.length} total, ${failed} failed, ${retried} retries)\n` +
    `overall agreement: ${(overall * 100).toFixed(1)}% | by class: ` +
    Object.entries(agreement).map(([k, v]) => `${k} ${(v.rate * 100).toFixed(0)}%`).join(", ") +
    `\ndisagreements → data/scenarios/${dataset}-disagreements.jsonl (triage: broken generation vs genuinely hard)`,
);
if (pending.length > 0 && failed > pending.length * 0.1) process.exit(1);
