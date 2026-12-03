#!/usr/bin/env node
/**
 * Stage 03 — enrich org worlds with agents, capability rosters and
 * connections. First LLM stage in the pipeline.
 *
 * Talks to any OpenAI-compatible chat-completions endpoint (Ollama,
 * llama.cpp, LM Studio, vLLM, a paid API). Every request and raw response is
 * logged to data/raw/gen/<dataset>/ as part of the reproducibility contract:
 * the paper's generation-reliability numbers come from these logs, and a
 * finished dataset can be audited generation by generation.
 *
 * Resumable: worlds already present in the output file are skipped, so an
 * interrupted run continues where it stopped and a failed org can be retried
 * by re-running the stage.
 *
 * --dry-run uses a deterministic built-in generator instead of an LLM
 * (marked generator:"dry-run" in every record) so downstream stages can be
 * developed and CI-tested without any model running.
 *
 * Usage:
 *   node scripts/03-enrich-worlds.mjs --dataset dev --dry-run
 *   node scripts/03-enrich-worlds.mjs --dataset dev \
 *     --endpoint http://localhost:11434/v1 --model <your-local-model>
 * Env fallbacks: DECISION_LAB_ENDPOINT, DECISION_LAB_MODEL, DECISION_LAB_API_KEY
 */
import { readFileSync, writeFileSync, appendFileSync, mkdirSync, existsSync } from "node:fs";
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
const concurrency = Math.max(1, Number(flag("concurrency", 1)));
const maxTokens = Number(flag("max-tokens", 4096));
const endpoint = flag("endpoint", process.env.DECISION_LAB_ENDPOINT ?? "http://localhost:11434/v1");
const model = flag("model", process.env.DECISION_LAB_MODEL ?? "");
const apiKey = process.env.DECISION_LAB_API_KEY ?? "";
const maxRetries = 2;

if (!dryRun && !model) {
  console.error(
    "No model given. Use --model <name> (and --endpoint if not Ollama on localhost),\n" +
      "or --dry-run for the deterministic no-LLM generator.",
  );
  process.exit(1);
}

const worldsPath = join(LAB, "data", "worlds", `${dataset}-orgs.jsonl`);
if (!existsSync(worldsPath)) {
  console.error(`Missing ${worldsPath} — run scripts/02-sample-worlds.mjs first`);
  process.exit(1);
}
const outPath = join(LAB, "data", "worlds", `${dataset}-orgs.enriched.jsonl`);
const genDir = join(LAB, "data", "raw", "gen", dataset);
mkdirSync(genDir, { recursive: true });
mkdirSync(join(LAB, "data", "manifests"), { recursive: true });
mkdirSync(join(LAB, "data", "stats"), { recursive: true });

const worlds = readFileSync(worldsPath, "utf8").trim().split("\n").map((l) => JSON.parse(l));
// Resume is keyed by orgId, so if the sampler re-ran with a different seed
// or org count, old enriched records would silently pair with different
// companies. Verify identity, fail loudly on drift.
const prior = new Map(
  existsSync(outPath)
    ? readFileSync(outPath, "utf8").trim().split("\n").filter(Boolean).map((l) => {
        const r = JSON.parse(l);
        return [r.orgId, r];
      })
    : [],
);
const drifted = worlds.filter((w) => prior.has(w.orgId) && prior.get(w.orgId).businessId !== w.businessId);
if (drifted.length > 0) {
  console.error(
    `Worlds changed since enrichment (${drifted.length} orgId(s) now refer to different companies, ` +
      `e.g. ${drifted[0].orgId}). The sampler ran with a different seed/count.\n` +
      `Delete ${outPath} and re-enrich, or regenerate worlds with the original settings.`,
  );
  process.exit(1);
}
const done = new Set(prior.keys());

// --- enrichment schema (kept in one place: prompt, validator, dry-run) ---
const RISK_CLASSES = ["local_read", "external_read", "external"];
const CHANNELS = ["email", "teams", "slack", "chat", "phone"];

function validate(e) {
  const errors = [];
  const str = (v) => typeof v === "string" && v.trim().length > 0;
  if (!str(e?.descriptionEn)) errors.push("descriptionEn missing");
  if (!str(e?.descriptionFi)) errors.push("descriptionFi missing");
  if (!Array.isArray(e?.agents) || e.agents.length < 2 || e.agents.length > 4)
    errors.push("agents must be 2-4");
  else
    for (const a of e.agents) {
      if (!str(a?.name) || !str(a?.purpose)) errors.push("agent needs name+purpose");
      if (!Array.isArray(a?.channels) || !a.channels.every((c) => CHANNELS.includes(c)))
        errors.push(`agent channels must be from ${CHANNELS.join("/")}`);
    }
  if (!Array.isArray(e?.capabilities) || e.capabilities.length < 5 || e.capabilities.length > 9)
    errors.push("capabilities must be 5-9");
  else
    for (const c of e.capabilities) {
      if (!str(c?.id) || !/^[a-z0-9-]+$/.test(c.id)) errors.push("capability id must be kebab-case");
      if (!str(c?.name) || !str(c?.description)) errors.push("capability needs name+description");
      if (!RISK_CLASSES.includes(c?.riskClass))
        errors.push(`capability riskClass must be ${RISK_CLASSES.join("/")}`);
    }
  if (!Array.isArray(e?.connections) || e.connections.length < 1 || e.connections.length > 4)
    errors.push("connections must be 1-4");
  return errors;
}

function prompt(world) {
  return `You are generating a fictional but realistic company profile for an enterprise agent platform.

Company (fictional): ${world.name}
Industry (Finnish TOL 2025 classification): ${world.tol2025.code} — ${world.tol2025.labelEn} / ${world.tol2025.labelFi}
Company age: ${world.ageBucket ?? "unknown"}

Invent what this specific company plausibly does within its industry, then design its AI-agent setup. Respond with ONLY a JSON object (no markdown fences, no commentary) with exactly these fields:
{
  "descriptionEn": "2-3 sentences, concrete and specific to this company",
  "descriptionFi": "same content in natural Finnish",
  "agents": [2-4 items: {"name": "...", "purpose": "one sentence", "channels": [subset of ${JSON.stringify(CHANNELS)}]}],
  "capabilities": [5-9 items: {"id": "kebab-case", "name": "...", "description": "one sentence, what a customer/employee request it handles", "riskClass": one of ${JSON.stringify(RISK_CLASSES)}}],
  "connections": [1-4 items: {"name": "...", "kind": "api"|"database"|"saas", "purpose": "one sentence"}]
}
Make capabilities distinct from each other and typical for this industry in Finland; include at least one capability that only makes sense for this specific industry.`;
}

// Deterministic no-LLM generator: bland but schema-valid, enough to build
// and test downstream stages. Marked so it can never be mistaken for data.
function dryRunEnrichment(world) {
  const label = world.tol2025.labelEn ?? "business";
  const kebab = (s, i) =>
    (s.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "").slice(0, 24) || "task") + "-" + i;
  return {
    descriptionEn: `${world.name} is a Finnish company in ${label.toLowerCase()}. It serves business customers domestically.`,
    descriptionFi: `${world.name} on suomalainen yritys toimialalla ${world.tol2025.labelFi ?? label}. Se palvelee yritysasiakkaita kotimaassa.`,
    agents: [
      { name: "Customer Service Agent", purpose: `Handles inbound customer requests about ${label.toLowerCase()}.`, channels: ["email", "chat"] },
      { name: "Back Office Agent", purpose: "Handles internal reporting and routine administration.", channels: ["teams"] },
    ],
    capabilities: [
      { id: kebab("quote-request", 1), name: "Quote request", description: "Prepares a price quote for a customer inquiry.", riskClass: "local_read" },
      { id: kebab("order-status", 2), name: "Order status", description: "Looks up the status of an existing order.", riskClass: "external_read" },
      { id: kebab("invoice-copy", 3), name: "Invoice copy", description: "Fetches a copy of an invoice for a customer.", riskClass: "external_read" },
      { id: kebab("complaint-intake", 4), name: "Complaint intake", description: "Registers a customer complaint for follow-up.", riskClass: "external" },
      { id: kebab(label, 5), name: `${label} task`, description: `Handles an industry-specific request in ${label.toLowerCase()}.`, riskClass: "local_read" },
    ],
    connections: [{ name: "CRM", kind: "saas", purpose: "Customer records and order history." }],
  };
}

async function callLlm(world, attempt, previousErrors) {
  const messages = [{ role: "user", content: prompt(world) }];
  if (previousErrors) {
    messages.push(
      { role: "assistant", content: previousErrors.raw },
      { role: "user", content: `That JSON was invalid: ${previousErrors.errors.join("; ")}. Respond again with ONLY the corrected JSON object.` },
    );
  }
  const res = await fetch(`${endpoint.replace(/\/$/, "")}/chat/completions`, {
    method: "POST",
    headers: { "Content-Type": "application/json", ...(apiKey ? { Authorization: `Bearer ${apiKey}` } : {}) },
    body: JSON.stringify({ model, messages, temperature: 0.8, max_tokens: maxTokens }),
  });
  if (!res.ok) throw new Error(`LLM endpoint HTTP ${res.status}: ${(await res.text()).slice(0, 200)}`);
  const body = await res.json();
  const raw = body.choices?.[0]?.message?.content ?? "";
  const { parsed, errors } = extractEnrichment(raw);
  return { raw, parsed, errors, usage: body.usage ?? null, attempt };
}

// Reasoning models may leak brace-laden thinking around the answer, so try
// candidates from most to least likely: the whole text, the last fenced
// block, each balanced top-level {...} span from last to first, and the
// widest first-{-to-last-} span. First candidate that parses AND validates
// wins; otherwise the best parse is kept so its errors feed the retry.
function extractEnrichment(raw) {
  const candidates = [raw.trim()];
  const fences = [...raw.matchAll(/```(?:json)?\s*([\s\S]*?)```/g)];
  if (fences.length) candidates.push(fences.at(-1)[1].trim());
  const spans = [];
  let depth = 0;
  let start = -1;
  let inStr = false;
  let esc = false;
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
      /* try next candidate */
    }
  }
  return best ?? { parsed: null, errors: ["no parseable JSON object found in response"] };
}

const t0 = Date.now();
let enriched = 0;
let failed = 0;
let retried = 0;

async function processWorld(world) {
  let record;
  const attempts = [];
  if (dryRun) {
    record = { ...world, ...dryRunEnrichment(world), generator: "dry-run" };
  } else {
    let result = null;
    for (let attempt = 0; attempt <= maxRetries; attempt++) {
      const prev = attempts.at(-1);
      try {
        result = await callLlm(world, attempt, prev && { raw: prev.raw, errors: prev.errors });
      } catch (err) {
        // Endpoint errors (context exceeded, connection lost) are this org's
        // failure, never the whole run's — the pool keeps draining and a
        // re-run retries failed orgs via resume. Node's fetch buries the
        // useful part (ECONNREFUSED etc.) in err.cause, so surface it.
        const cause = err?.cause?.code ?? err?.cause?.message ?? "";
        result = {
          raw: "",
          parsed: null,
          errors: [`${err?.message ?? err}${cause ? ` (${cause})` : ""}`],
          usage: null,
          attempt,
        };
      }
      attempts.push(result);
      if (result.errors.length === 0) break;
      retried++;
    }
    writeFileSync(
      join(genDir, `${world.orgId}.json`),
      JSON.stringify(
        { orgId: world.orgId, model, endpointHost: new URL(endpoint).host, prompt: prompt(world), attempts, at: new Date().toISOString() },
        null,
        2,
      ),
    );
    if (result.errors.length > 0) {
      failed++;
      console.warn(`${world.orgId}: failed after ${attempts.length} attempt(s): ${result.errors.join("; ")}`);
      return;
    }
    record = { ...world, ...result.parsed, generator: model };
  }
  appendFileSync(outPath, JSON.stringify(record) + "\n");
  enriched++;
  if (enriched % 10 === 0) console.log(`${enriched} enriched…`);
}

// Worker pool: local servers expose parallel slots (e.g. LM Studio defaults
// to 4) — --concurrency fills them; completion order does not matter since
// output is keyed by orgId.
const pending = worlds.filter((w) => !done.has(w.orgId));
let cursor = 0;
await Promise.all(
  Array.from({ length: Math.min(concurrency, pending.length) }, async () => {
    for (;;) {
      const i = cursor++;
      if (i >= pending.length) return;
      await processWorld(pending[i]);
    }
  }),
);

const outWorlds = readFileSync(outPath, "utf8").trim().split("\n").filter(Boolean).map((l) => JSON.parse(l));
const mean = (xs) => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : 0);
const stats = {
  stage: "03-enrich-worlds",
  dataset,
  generator: dryRun ? "dry-run" : model,
  enrichedTotal: outWorlds.length,
  enrichedThisRun: enriched,
  failedThisRun: failed,
  retriesThisRun: retried,
  meanAgents: Number(mean(outWorlds.map((w) => w.agents?.length ?? 0)).toFixed(2)),
  meanCapabilities: Number(mean(outWorlds.map((w) => w.capabilities?.length ?? 0)).toFixed(2)),
  generatedAt: new Date().toISOString(),
};
writeFileSync(join(LAB, "data", "stats", "worlds-enriched.json"), JSON.stringify(stats, null, 2));
writeFileSync(
  join(LAB, "data", "manifests", `03-enrich-worlds.${dataset}.json`),
  JSON.stringify({ ...stats, endpointHost: dryRun ? null : new URL(endpoint).host, durationMs: Date.now() - t0 }, null, 2),
);
console.log(
  `${enriched} enriched this run (${outWorlds.length} total, ${failed} failed, ${retried} retries) → ${outPath}`,
);
if (failed > worlds.length * 0.1) process.exit(1);
