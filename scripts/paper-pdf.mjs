#!/usr/bin/env node
/**
 * Build paper/paper.pdf from the rendered paper/paper.md.
 *
 * Not part of the zero-dependency pipeline: needs the `marked` package
 * (resolved from this folder, the repository root, or NODE_PATH) and a
 * Chromium-family browser for headless printing (--browser <exe>, or
 * Chrome / Edge in their default Windows locations).
 *
 *   node scripts/render-paper.mjs && node scripts/paper-pdf.mjs
 */
import { readFileSync, writeFileSync, existsSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { createRequire } from "node:module";
import { execFileSync } from "node:child_process";

const LAB = join(dirname(fileURLToPath(import.meta.url)), "..");
const arg = (name) => {
  const i = process.argv.indexOf(name);
  return i > -1 ? process.argv[i + 1] : undefined;
};

const require = createRequire(import.meta.url);
const { marked } = require("marked");

const browser =
  arg("--browser") ??
  [
    "C:/Program Files/Google/Chrome/Application/chrome.exe",
    "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
    "C:/Program Files/Microsoft/Edge/Application/msedge.exe",
  ].find(existsSync);
if (!browser) {
  console.error("No Chromium-family browser found; pass --browser <exe>.");
  process.exit(1);
}

const md = readFileSync(join(LAB, "paper", "paper.md"), "utf8").replace(/<!--[\s\S]*?-->\n?/g, "");
if (md.includes("⟨")) {
  console.error("paper.md still contains ⟨…⟩ markers (missing numbers or author line); refusing to build.");
  if (!process.argv.includes("--allow-markers")) process.exit(1);
}
const title = (md.match(/^# (.+)$/m) ?? [, "Paper"])[1];

// Latin Modern (GUST Font License) is used when its OpenType files are in
// paper/fonts/ (from CTAN, fonts/lm/fonts/opentype/public/lm/); otherwise
// the stack below falls back to an installed serif.
const face = (family, file, weight = "normal", style = "normal") =>
  existsSync(join(LAB, "paper", "fonts", file))
    ? `@font-face { font-family: "${family}"; src: url("fonts/${file}"); font-weight: ${weight}; font-style: ${style}; }\n`
    : "";
const faces =
  face("LM Paper", "lmroman10-regular.otf") +
  face("LM Paper", "lmroman10-bold.otf", "bold") +
  face("LM Paper", "lmroman10-italic.otf", "normal", "italic") +
  face("LM Paper", "lmroman10-bolditalic.otf", "bold", "italic") +
  face("LM Paper Title", "lmroman17-regular.otf") +
  face("LM Paper Head", "lmroman12-bold.otf", "bold") +
  face("LM Paper Mono", "lmmono10-regular.otf");

const css = `${faces}
h1 { font-family: "LM Paper Title", var(--serif); }
h2 { font-family: "LM Paper Head", var(--serif); }
h2.abstract { font-family: var(--serif); }
@page { size: Letter; margin: 0.95in 0.9in 1in; @bottom-center { content: counter(page); font-family: var(--serif); font-size: 10pt; } }
:root { --serif: "LM Paper", "Latin Modern Roman", "LM Roman 10", "CMU Serif", "Cambria", "Georgia", serif; }
body { font-family: var(--serif); font-size: 11pt; line-height: 1.3; color: #000; margin: 0; }
h1 { font-size: 17pt; font-weight: normal; line-height: 1.25; text-align: center; margin: 0.5in 0.6in 22pt; }
.front p { text-align: center; margin: 0; }
.front p:nth-child(1) { font-size: 12pt; }
.front p:nth-child(2) { font-size: 10pt; margin-bottom: 16pt; }
.front p:nth-child(3) { font-size: 12pt; margin-bottom: 22pt; }
.front p:nth-child(4) { font-size: 10pt; margin-bottom: 14pt; }
h2.abstract { font-size: 10pt; text-align: center; margin: 0 0 6pt; }
.abstract-body { margin: 0 0.45in 20pt; font-size: 10pt; line-height: 1.25; }
h2 { font-size: 14.3pt; margin: 22pt 0 9pt; break-after: avoid; }
h2 .num { display: inline-block; min-width: 0.36in; }
p { margin: 0 0 8pt; text-align: justify; hyphens: auto; orphans: 2; widows: 2; }
ul, ol { margin: 0 0 8pt; padding-left: 20pt; }
li { margin-bottom: 4pt; text-align: justify; hyphens: auto; }
code { font-family: "LM Paper Mono", "Latin Modern Mono", "Consolas", monospace; font-size: 9.5pt; }
p.caption { font-size: 9pt; line-height: 1.25; margin: 14pt 0 5pt; break-after: avoid; }
table { border-collapse: collapse; margin: 0 auto 14pt; font-size: 8.5pt; line-height: 1.2; border-top: 0.9pt solid #000; border-bottom: 0.9pt solid #000; }
table.wide { width: 100%; font-size: 7.8pt; }
th, td { padding: 2.6pt 6pt; text-align: right; vertical-align: top; }
th { font-weight: normal; border-bottom: 0.5pt solid #000; padding: 4pt 6pt; }
th:nth-child(-n+2), td:nth-child(-n+2) { text-align: left; white-space: nowrap; }
tbody tr:first-child td { padding-top: 4.5pt; }
tr { break-inside: avoid; }
.float { break-inside: avoid; }
.refs ol { font-size: 10pt; padding-left: 22pt; }
.refs li { text-align: left; }
a { color: inherit; text-decoration: none; overflow-wrap: anywhere; }
`;

let body = marked.parse(md);
// Title block: the paragraphs between the title and the abstract.
body = body.replace(/(<h1>[\s\S]*?<\/h1>)([\s\S]*?)(<h2>Abstract<\/h2>\s*)(<p>[\s\S]*?<\/p>)/, (_, h1, front, _h2, abs) =>
  `${h1}<div class="front">${front}</div><h2 class="abstract">Abstract</h2><div class="abstract-body">${abs}</div>`);
// "1. Introduction" -> LaTeX-style "1  Introduction".
body = body.replace(/<h2>(\d+)\.\s+/g, '<h2><span class="num">$1</span>');
// Captions sit above their table; tables with more than five columns span the text width.
body = body.replace(/<p>(<strong>Table \d+:<\/strong>)/g, '<p class="caption">$1');
body = body.replace(/<table>([\s\S]*?)<\/table>/g, (m, inner) =>
  ((inner.match(/<thead>[\s\S]*?<\/thead>/)?.[0].match(/<th/g) ?? []).length > 5 ? '<table class="wide">' : "<table>") + inner + "</table>");
// A caption and its table stay on one page.
body = body.replace(/<p class="caption">[\s\S]*?<\/p>\s*<table[\s\S]*?<\/table>/g, (m) => `<div class="float">${m}</div>`);
body = body.replace(/(<h2>References<\/h2>)([\s\S]*)$/, '$1<div class="refs">$2</div>');

const html = `<!doctype html><html lang="en"><head><meta charset="utf-8"><title>${title}</title><style>${css}</style></head><body>${body}</body></html>`;
const htmlPath = join(LAB, "paper", "paper.html");
const pdfPath = join(LAB, "paper", "paper.pdf");
writeFileSync(htmlPath, html);
execFileSync(browser, [
  "--headless",
  "--disable-gpu",
  "--no-pdf-header-footer",
  `--print-to-pdf=${pdfPath}`,
  pathToFileURL(htmlPath).href,
], { stdio: "ignore" });
console.log(`paper/paper.pdf built with ${browser}`);
