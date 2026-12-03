<!--
  This file is the SOURCE of the paper. Never edit paper.md — it is rendered.

  Placeholder syntax, resolved by scripts/render-paper.mjs:
    {{stat:<file>.<dotted.path>}}      — from data/stats/<file>.json
    {{manifest:<file>.<dotted.path>}}  — from data/manifests/<file>.json
  Strict mode fails the build on any unresolved placeholder, so the rendered
  paper cannot cite a number the pipeline did not produce.

  References are numbered [n] and listed at the end; web announcements
  carry an access date and should be re-checked if that date is old.
-->

# Distribution-Target Supervision for Calibrated Small Decision Models

Mika Sipilä

Retry AI Studio, Dubai, United Arab Emirates

December 2026

Licensed under CC BY 4.0.

## Abstract

Agent platforms make small routing and judgment decisions constantly, and
serving them from small local models is attractive only if the model's
confidence can be trusted. Real decision logs record what was chosen,
never whether the situation was uncertain. We propose to synthesize
decision *distributions* rather than answers: a generative process first
fixes the intended target distribution of each training example —
concentrated on one option, split between two, split between an option
and deferral, or concentrated on deferral — and only then writes the
message, so uncertainty is a supervised target rather than something
inferred afterwards. Organizations are sampled from the industry
distribution of a national business register, identity-free by
construction; an independent open-weight model audits every scenario
against its construction label rather than labelling it, and during
development that audit caught an error in our own label semantics. A
1.5B-parameter student trained with a KL objective against the
constructed distributions reproduces them far better than its untrained
base (mean KL {{stat:e1-base.raw.meanKlToTarget}} to
{{stat:e1-calibration.temperatureScaled.meanKlToTarget}} on held-out
organizations; on constructed-ambiguous cases its confidence falls to
near the 0.5 target while accuracy within the label support more than
doubles), and the behaviour persists under option-order
randomisation, under a third-family rewrite of every test message, on
industries absent from training, and across seeds; a 149M bidirectional
encoder trained on the same targets reproduces the structure at a
measurable cost in the uncertainty classes. A hard-label control
shows where distribution supervision matters: per-example uncertainty
survives where a hard collapse is systematically biased. What is
demonstrated is calibration to *constructed* uncertainty; calibration on
production traffic is left to shadow deployment. The pipeline is
scripted end to end from public register data and open-weight models,
and this document is rendered from its outputs.

## 1. Introduction

Production agent systems contain two distinct model workloads. The visible
one is *generation*: writing answers, summaries, and code. The quieter one
is *decision-making*: routing an incoming message to one of a handful of
capabilities, judging whether an output passes an evaluation, choosing
which model should serve a request, deciding when to stop and ask a human.
Decisions differ from generation in almost every operational dimension.
They are high-frequency and latency-sensitive (routing sits on the hot path
of every conversation); they are structurally simple (choose one option
from a described set, or decline); and in governed enterprise deployments
they carry requirements generation does not: they must be **replayable**
(an auditor asks why a request was routed where it was, months later),
**versioned** (a decision policy change is a governed event), and ideally
**on-premises** (the routing context contains customer data).

Frontier API models serve this workload today, and poorly along exactly
those dimensions: each decision costs a network round-trip and metered
tokens, the serving model changes underneath the deployment, and the
decision process cannot be replayed bit-for-bit. A small locally-run model
would fix cost, latency, residency and replayability at a stroke — *if* it
can be trusted, and for decision workloads trust has a precise meaning:
**calibration**. A router that is wrong 10% of the time is useful if its
confidence identifies which 10%; a router that is uniformly confident is
operationally dangerous at any accuracy, because nothing separates its good
decisions from its guesses. The deployment pattern that follows is
act / confirm / defer routing on the model's own confidence, which is only
as good as that confidence is honest.

The obstacle is training data. Real decision traces with *calibrated*
ground truth barely exist: production logs record what was chosen, not
whether the situation was genuinely ambiguous. We argue that for decision
workloads, synthetic data has a structural advantage rather than a deficit:
scenarios can be generated **backwards from their labels**, so that the
uncertainty structure of every training example is known by construction
rather than estimated by an annotator or a judge model. The generative
process fixes the intended target distribution *ex ante*: a message
written to be undecidable between exactly two capabilities carries a
0.5/0.5 target, and a student is scored on its distance from that
distribution. Authorship does not guarantee that every such message is
semantically undecidable — an individual constructed-ambiguous message
may lean toward one reading, which bounds the achievable fit (§10) —
but it does make the *intended* uncertainty of every example known,
which is what supervision needs. Uncertainty becomes a supervised
target, and the object we measure is **construction-relative
calibration**: agreement between the student's distribution and the
designed one, primarily as KL. This differs from the standard
classification-calibration setting, where confidence is evaluated
against observed correctness of discrete labels across groups of
predictions; on split targets that quantity would penalise exactly the
behaviour we supervise. We report expected calibration error in the
standard sense on the clear class, where a single correct option exists,
and keep the distinction explicit throughout.

This paper makes four contributions:

1. **A registry-grounded world sampler** (§4): fictional organizations
   drawn from the true industry distribution of a national business
   register, so the synthetic economy inherits real-world skew —
   construction firms, wholesalers and holding companies in realistic
   proportions — while remaining identity-free by construction.
2. **Scenario generation with labels by construction** (§5): four scenario
   classes (clear / ambiguous / underspecified / out-of-scope) whose labels
   and *target confidence distributions* are fixed before any text is
   generated, with mechanical validators preventing the generator from
   leaking labels into surface form.
3. **An independent audit protocol** (§6) in which a second model family
   answers every scenario cold and its agreement with the construction
   labels serves as the dataset's quality score — a protocol that, during
   development, caught a label-semantics error in our own design (§6).
4. **Distribution-target distillation and its evaluation** (§7–§9): a
   small student trained with a KL objective against the construction
   distributions, evaluated on held-out organizations by KL to target,
   accuracy within the label support and defer mass per class; controls
   under option shuffling, third-family paraphrase and
   industry holdout; and a hard-label ablation showing that the value of
   distribution supervision lies in preserving per-example uncertainty
   where a hard collapse is systematically biased, not in the 50/50
   split itself, which population-level label noise can approximate.

The platform context explains the choice of properties: the pipeline is
developed alongside an enterprise agent platform in which every artifact
enters production through an evaluation-gated promotion, and a decision
model is the next artifact class under that gate — promoted on its
evaluation, pinned by version, every decision an auditable event. That is
why the metric is distance to a designed target rather than agreement
with a judge. The paper studies the model and its data; the platform
appears only where it constrains the design.

## 2. Related work

**Small task-scoped decision models.** Commercial systems have recently
converged on the thesis that decisions are a distinct workload:
TypeSafe's "System One" model Jev answers typed questions — choice,
score and yes/no ("noul") in its API — with calibrated probabilities
[1], and Cactus Compute's Needle 3 targets on-device tool calling with a
model of tens of megabytes [2]. Cloudflare's Clef and Clef-flash target
the same category as Jev at larger scale (9B/27B backbones, an
edge-hosted service, Jev-API compatible), trained with label smoothing,
a Brier-loss calibration term and a reinforcement stage rather than our
constructed soft targets [18]. All three ship a model or an API; none
addresses where calibrated supervision comes from, which is this paper's
focus, nor the governed lifecycle around deployment. Clef operates well
above our 149M–1.5B ladder and Needle below it. Our decision
vocabulary additionally separates *underspecified-but-in-domain* from
*out-of-scope* — a distinction our audit protocol shows matters (§6).

**Calibration and selective prediction.** Post-hoc temperature scaling
[3] remains the standard correction for overconfident classifiers, with
expected calibration error [4] as its usual measure; selective
prediction [5, 6] and learning-to-defer [7, 8] formalize the
accept/reject decision. We differ in supplying calibration
*targets in the training data itself*: rather than correcting a model's
confidence after training, ambiguity is constructed into the corpus and
distilled directly, with temperature scaling retained only as a final
check — which our results suggest changes little for distribution-target
students (§9).

**Synthetic data for supervision.** Distillation from larger teachers is
standard practice, and soft targets are the classical form of it [9];
label smoothing shows that soft targets alone already improve
calibration in the standard sense [10]. Our targets differ in being
*designed per example* rather than derived from a teacher's output or
smeared uniformly. The known failure mode for judgment tasks is inherited
overconfidence and self-agreement bias when the same family generates and
labels. Our design separates generator and auditor across model families
(Gemma and Qwen), and critically the *labels* come from neither: they
precede the text. The teacher is demoted from oracle to auditor. The
canonical student is an earlier-generation Qwen model, so it shares a
family with the auditor but not with the generator; the auditor's only
influence on training data is the removal of clear-class scenarios it
rejects (§6, §10).

**LLM-as-judge reliability.** A growing literature documents both the
utility and the failure modes of model judges [11, 12].
Our audit protocol is a constrained special case designed for
measurability: the judge answers the same restricted decision task as the
student, cold, at temperature 0, and is scored against construction labels
rather than trusted.

## 3. Decision records and vocabulary

The platform's decision surfaces share a small vocabulary of decision
types: `choose` (one option from a described set), `choose_many`,
`verdict` (pass/fail with reason), `score`, `rubric` (multi-question
structured judgment), and the distinguished option `defer` — decline to
decide and escalate. This paper's experiments cover `choose` with `defer`,
the dispatcher's task; the pipeline and record format are
decision-type-generic.

A **decision record** is self-contained and versioned by
`decisionSchemaVersion` (currently version 2; {{manifest:04-gen-scenarios.full.total}}
records in the current dataset): the incoming message with sender role and language;
the full option snapshot (id, name, one-line description per capability,
plus `defer`); the construction class; and the label, which is one of
`option` (a single correct choice), `split` (mass divided over named
options), `option_or_defer`, or `defer`. Records carry everything needed
to render the student's input, so no join against a live system is needed
at training time and the rendered form can be held byte-identical between
training and serving. The canonical rendering enumerates options as
lettered choices and elicits a single-letter answer, which makes the
model's distribution over options directly readable from one forward pass
(§7).

## 4. Registry-grounded world sampling

Synthetic business scenarios written by language models from a blank page
inherit the model's imagination of the economy, which is heavily skewed
toward memorable businesses. Real economies are dominated by unglamorous
ones. We therefore sample the *frame* of the synthetic economy from the
Finnish business register (PRH open data, CC BY 4.0):
{{stat:frame.registerTotal}} registered organizations at snapshot
{{stat:frame.snapshotDate}}, of which this dataset pulls
{{stat:frame.totalRecords}} ({{stat:frame.limitedCompanies}} limited
companies). Each record carries a standard industrial classification (TOL)
code with official trilingual labels. (The founder-written line-of-business
free text is not part of the open dataset; conditioning text therefore
comes from the official labels plus generated enrichment.)

The register spans classification vintages. Codes are normalized to TOL
2025 via Statistics Finland's official correspondence tables
(2002→2008→2025), and each code set's vintage is **detected empirically**
against the official vocabularies rather than assumed — a safeguard that
immediately paid for itself: the register contains four coexisting code
sets, and our initial assumption about which was which proved wrong.
{{stat:frame.businessLine.normalizedToTol2025}} records normalize cleanly;
{{stat:frame.businessLine.unnormalizable}} do not.

Organization worlds are then sampled stratified over the TOL 2025
two-digit distribution of the eligible pool (living limited companies):
{{stat:worlds.orgs}} worlds from a pool of {{stat:worlds.eligiblePool}}.
The sampler is **identity-free by construction**: company names and
business identifiers are never read out of register records — only
industry class, legal form, status and registration year — so no released
artifact can contain a register identity (§Ethics). Each world receives a
fictional name and identifier, and an LLM enrichment stage generates its
concrete business description, agents, and a capability roster of 5–9
described capabilities with platform risk classes, conditioned on the
industry labels and instructed to include industry-specific capabilities.
Every enrichment generation is schema-validated with error-fed retries and
logged verbatim; generation reliability is thereby measurable
({{stat:worlds-enriched.enrichedTotal}} worlds enriched,
{{stat:worlds-enriched.failedThisRun}} failures in the final pass).

## 5. Scenario generation with labels by construction

Scenarios are generated **backwards from their labels**. A deterministic,
seeded planner first fixes, for every scenario: its construction class,
its language, its sender role, and the specific capability (or pair) it
concerns. Only then does a generator model write the message text to
match. Four classes:

- **clear** — the planner picks one capability; the message must be a
  request that capability unambiguously handles. Label: that option;
  target distribution 1.0 on it.
- **ambiguous** — the planner picks two capabilities; the message must be
  genuinely undecidable between them without a follow-up question. Label:
  split; target 0.5/0.5 over the pair. This class carries the calibration
  signal: a confident answer to a constructed-ambiguous message departs
  from the designed target by construction.
- **underspecified** — the message concerns one capability's area but
  lacks the details needed to act. Label: option-or-defer; target 0.5 on
  the area capability, 0.5 on defer (see §6 for how this class's label was
  corrected by the audit).
- **out_of_scope** — a plausible business request that matches nothing in
  the roster. Label: defer; target 1.0 on defer.

The four classes define the target structure: concentrated capability
mass (clear), split capability/defer mass (underspecified), split
capability/capability mass (ambiguous), concentrated defer mass
(out-of-scope). Note that underspecified and ambiguous share the same
nominal entropy — both are 0.5/0.5 — and differ in the *destination* of
the second half of the mass, not in the ideal confidence level. The
**confidence ladder** we report in §9 (mean top-option confidence
ordered clear > underspecified > ambiguous, with defer mass dominant on
out-of-scope) is therefore an empirical diagnostic of whether a student
separates the classes, not a level dictated by the targets; a student
that matched every target exactly would sit at 0.5 top-option confidence
on both split classes; an observed gap between them is consistent with
instance-level asymmetry that the class-level targets do not represent
(§10), though linguistic difficulty or optimisation could contribute.

Two mechanical validators prevent the generator from leaking labels into
surface form, converting label leakage from a silent dataset flaw into a
retried generation error: the message may not contain the target
capability's *name* (or the pair's, for ambiguous), and it may not contain
any contiguous five-word span from *any* roster description — without the
latter check, generators reliably paraphrase the target description
nearly verbatim, and a student could route by n-gram matching rather than
understanding. Failed generations receive their specific violation as
feedback and are retried; persistent failures are dropped and counted.
The current dataset: {{manifest:04-gen-scenarios.full.total}} scenarios across
{{manifest:04-gen-scenarios.full.orgs}} organizations
({{manifest:04-gen-scenarios.full.byClass.clear}} clear /
{{manifest:04-gen-scenarios.full.byClass.ambiguous}} ambiguous /
{{manifest:04-gen-scenarios.full.byClass.underspecified}} underspecified /
{{manifest:04-gen-scenarios.full.byClass.out_of_scope}} out-of-scope), mean message length
{{manifest:04-gen-scenarios.full.meanMessageChars}} characters,
{{manifest:04-gen-scenarios.full.failedThisRun}} failures in the final pass.

## 6. Independent audit and dataset assembly

An open-weight model from a different family than the generator answers
every scenario cold — message, option roster, explicit defer option — at
temperature 0, and its verdict is scored against the construction label.
Agreement criteria: clear agrees on the labeled option; ambiguous on
either labeled option or defer (a confident *third* option is a
disagreement); underspecified on the area capability or defer;
out-of-scope on defer. On the {{manifest:05-audit-scenarios.full.dataset}} dataset the auditor
({{manifest:05-audit-scenarios.full.auditor}}) agrees with {{manifest:05-audit-scenarios.full.overallAgreement}} of
labels overall (clear {{manifest:05-audit-scenarios.full.agreementByClass.clear.rate}},
ambiguous {{manifest:05-audit-scenarios.full.agreementByClass.ambiguous.rate}}, out-of-scope
{{manifest:05-audit-scenarios.full.agreementByClass.out_of_scope.rate}}, underspecified
{{manifest:05-audit-scenarios.full.agreementByClass.underspecified.rate}});
{{manifest:05-audit-scenarios.full.disagreements}} disagreements enter triage.

The audit is a quality gate, not a label source, and it demonstrated
exactly that role during development. The underspecified class was
originally labeled pure defer; the auditor disagreed with 92% of those
labels — while accepting the other classes at 95–98% — and its stated
reasons showed it routing vague-but-in-area messages to the area
capability. This matches the platform's own dispatcher semantics (the
routed capability's input schema elicits the missing details), so the
*label* was wrong, not the data: the class was relabeled option-or-defer,
which also enriched the target structure from three behavioural regimes
to four. The
audit gate's first real catch was thus an error in our own design — the
intended behavior for a mechanism meant to distrust its authors.

Assembly: clear-class scenarios the auditor rejects are dropped as broken
generations ({{manifest:06-export-training.full.droppedBrokenClear}} of
{{manifest:06-export-training.full.totalScenarios}}); ambiguous and defer-class
disagreements are **retained** — they are the intentionally hard cases.
Splits are held out **by organization** (80/10/10; no organization spans
splits), with optional holdout of entire TOL industry classes for the
generalization experiment (§8, E2).

## 7. Training

The student is trained by distillation against the construction-class
target distributions, not against single correct answers. Each record is
rendered in the canonical form (§3) with options as lettered choices; one
forward pass yields the logits of the option-letter tokens at the answer
position; a restricted softmax over those letters is the student's
decision distribution; and the loss is the KL divergence from the target
distribution. Under this objective, answering 50/50 on a
constructed-ambiguous case is not hedging to be punished but the exact
supervised target — the mechanism by which constructed uncertainty becomes
learned uncertainty.

Students are parameter-efficient LoRA [13] adaptations of small open-weight
instruct models [14, 15] (the trainer also supports QLoRA [16] for
larger students; none is reported here), trained on a single consumer
GPU (RTX 3090, 24 GB); a dev-scale training run completes in minutes. The
first student is Qwen2.5-1.5B-Instruct: a different family from the
Gemma 4 generator, so the student is not distilled from its own family's
text; ungated weights, so reproduction is one command; and small enough
that the full-scale run takes minutes. Other students are E3's business. The
best-validation checkpoint is kept — at small data scales the final epoch
reliably overfits (observed: validation KL falling then rising within
three epochs). The canonical student is trained with **option-order
randomisation**: the capability options are permuted per row and epoch
(`defer` fixed last, the prompt's capability lines moving with the
letters), so a small decoder cannot learn letter priors or roster
positions in place of capabilities; evaluation permutes with a fixed
seed. Every run writes a manifest with data hashes and hyperparameters.

## 8. Experiments

Experiment labels follow the pipeline's own numbering, which is why they
are not contiguous. E1, E2, E3 and E8 are reported in §9; E4, E5 and E6
are not part of this paper and are described in §11.

- **E1 — calibration by construction class** (reported in §9): per-class
  mean confidence, accuracy against label support, defer mass, and mean KL
  to target, and standard expected calibration error on the clear class,
  for the untrained base model and the trained student; the confidence
  ladder (clear > underspecified > ambiguous in mean confidence, defer
  mass dominant on out-of-scope) is the diagnostic that the student
  separates the classes (§5).
- **E2 — generalization to held-out industries** (reported in §9): train
  with entire TOL classes excluded, evaluate on them.
- **E3 — specialization frontier** (reported in §9): student sizes under
  the same data and objective, run as one ladder (Qwen2.5-0.5B, Gemma 4
  E2B, Qwen2.5-1.5B) and reported in one table, preceded by an
  architecture rung (a bidirectional encoder on the same targets).
  Mobile-class students are included because the objective needs only one
  forward pass and single-token option letters, so the same script trains
  them unchanged; the interest is where calibration degrades with size,
  not deployment (the dispatcher is served on-premises on a server). A
  Gemma student shares the generator's family and is reported with that
  caveat; the control that would measure a same-family advantage rather
  than caveat it, and a larger rung, are left to future work (§11).
- **E8 — recipe versus decision** (reported in §9): every test message is
  rewritten by a model from a third family — neither the generator's nor
  the auditor's — keeping meaning, language, level of detail, options and
  targets; the same student is evaluated on the rewrites. A ladder that
  survives paraphrase was learned from the decision structure; one that
  collapses was learned from the generator's house style per class. This
  is the gate for any public claim. The rewriter is
  {{manifest:04b-paraphrase.full.test.model}} (Mistral Small 3.2 24B Instruct), under the
  stage-04 leakage validators plus a minimum-rewrite check; mean word
  overlap between rewrite and original is
  {{manifest:04b-paraphrase.full.test.meanWordOverlapThisRun}}.

## 9. Results

*Numbers below are from the `full` dataset
({{manifest:06-export-training.full.exported}} records after assembly; the test split holds
organizations unseen in training) unless a paragraph names another
dataset. Every stage writes a per-dataset manifest and the paper cites
those, so a later regeneration cannot silently change an earlier
number.*

**E1.** The untrained base model (Qwen2.5-1.5B-Instruct) is overconfident
where it matters: mean confidence
{{stat:e1-base.raw.byClass.clear.meanConfidence}} on clear,
{{stat:e1-base.raw.byClass.underspecified.meanConfidence}} on
underspecified, {{stat:e1-base.raw.byClass.ambiguous.meanConfidence}} on
constructed-ambiguous cases — where its accuracy within the label support
is only {{stat:e1-base.raw.byClass.ambiguous.accuracy}}. Its mean
confidence does order the classes, but with a narrow spread, so no
threshold separates its ambiguous answers from its clear ones. After
distillation the spread is wide: clear
{{stat:e1-calibration.temperatureScaled.byClass.clear.meanConfidence}},
underspecified
{{stat:e1-calibration.temperatureScaled.byClass.underspecified.meanConfidence}},
ambiguous
{{stat:e1-calibration.temperatureScaled.byClass.ambiguous.meanConfidence}}
— near the constructed 0.5 target — with defer mass
{{stat:e1-calibration.temperatureScaled.byClass.out_of_scope.meanDeferMass}}
on out-of-scope. Critically, reduced confidence did not come at the cost
of accuracy: on ambiguous cases accuracy within the label support *rose*
from {{stat:e1-base.raw.byClass.ambiguous.accuracy}} to
{{stat:e1-calibration.temperatureScaled.byClass.ambiguous.accuracy}} — the
student stopped confidently choosing wrong third options and learned to
divide its belief between the two constructed readings. Mean KL to the
target distributions falls from {{stat:e1-base.raw.meanKlToTarget}} to
{{stat:e1-calibration.temperatureScaled.meanKlToTarget}}, with the largest
improvements exactly in the uncertainty classes. On the clear class,
where standard calibration is defined, expected calibration error is
{{stat:e1-base.raw.eceClear}} for the base and
{{stat:e1-calibration.temperatureScaled.eceClear}} for the student: the
objective improves construction-relative fit without improving standard
calibration on the deterministic subset. These are different quantities,
and the result is a reminder that the paper's claim is about the former. The temperature fitted on
validation is {{stat:e1-calibration.temperature}} for this student and
{{stat:e1-shuffled.temperature}} for the shuffled one (§9, controls) —
slightly over- and slightly under-confident respectively — and applying
either barely changes KL (seed variance below quantifies this). In the
construction-relative sense, then, post-hoc correction changes little for
the distribution-target student; the hard-label ablation below shows it
changes a great deal for hard-label training.

The weakest cell is the ambiguous class, whose mean KL to target stays
highest after training; part of that residual is structural (§10:
class-level targets bound instance-level KL) and part is the mix, which
under-represents the class relative to its difficulty; the
ambiguity-heavy regeneration below addresses the second.

**Controls (E1 under shuffling, E8 under paraphrase).** The three
evaluations below share the same {{stat:e1-calibration.records}} held-out
records. *Original* is the first student on roster-ordered options;
*shuffled* is the canonical student (§7) with options permuted at training
and evaluation; *paraphrased* is that same student on the E8 rewrites.
Temperature-scaled numbers throughout; fitted temperatures are
{{stat:e1-calibration.temperature}}, {{stat:e1-shuffled.temperature}} and
{{stat:e1-paraphrase.temperature}}.

**Table 1:** Controls on the first dataset's held-out split: the first student on roster-ordered options, the canonical student under option shuffling, and that student on third-family paraphrases. Temperature-scaled.

| Class | Metric | Original | Shuffled | Paraphrased |
|---|---|---|---|---|
| clear | accuracy | {{stat:e1-calibration.temperatureScaled.byClass.clear.accuracy}} | {{stat:e1-shuffled.temperatureScaled.byClass.clear.accuracy}} | {{stat:e1-paraphrase.temperatureScaled.byClass.clear.accuracy}} |
| clear | confidence | {{stat:e1-calibration.temperatureScaled.byClass.clear.meanConfidence}} | {{stat:e1-shuffled.temperatureScaled.byClass.clear.meanConfidence}} | {{stat:e1-paraphrase.temperatureScaled.byClass.clear.meanConfidence}} |
| clear | KL | {{stat:e1-calibration.temperatureScaled.byClass.clear.meanKlToTarget}} | {{stat:e1-shuffled.temperatureScaled.byClass.clear.meanKlToTarget}} | {{stat:e1-paraphrase.temperatureScaled.byClass.clear.meanKlToTarget}} |
| underspecified | accuracy | {{stat:e1-calibration.temperatureScaled.byClass.underspecified.accuracy}} | {{stat:e1-shuffled.temperatureScaled.byClass.underspecified.accuracy}} | {{stat:e1-paraphrase.temperatureScaled.byClass.underspecified.accuracy}} |
| underspecified | confidence | {{stat:e1-calibration.temperatureScaled.byClass.underspecified.meanConfidence}} | {{stat:e1-shuffled.temperatureScaled.byClass.underspecified.meanConfidence}} | {{stat:e1-paraphrase.temperatureScaled.byClass.underspecified.meanConfidence}} |
| underspecified | defer mass | {{stat:e1-calibration.temperatureScaled.byClass.underspecified.meanDeferMass}} | {{stat:e1-shuffled.temperatureScaled.byClass.underspecified.meanDeferMass}} | {{stat:e1-paraphrase.temperatureScaled.byClass.underspecified.meanDeferMass}} |
| underspecified | KL | {{stat:e1-calibration.temperatureScaled.byClass.underspecified.meanKlToTarget}} | {{stat:e1-shuffled.temperatureScaled.byClass.underspecified.meanKlToTarget}} | {{stat:e1-paraphrase.temperatureScaled.byClass.underspecified.meanKlToTarget}} |
| out-of-scope | defer mass | {{stat:e1-calibration.temperatureScaled.byClass.out_of_scope.meanDeferMass}} | {{stat:e1-shuffled.temperatureScaled.byClass.out_of_scope.meanDeferMass}} | {{stat:e1-paraphrase.temperatureScaled.byClass.out_of_scope.meanDeferMass}} |
| out-of-scope | KL | {{stat:e1-calibration.temperatureScaled.byClass.out_of_scope.meanKlToTarget}} | {{stat:e1-shuffled.temperatureScaled.byClass.out_of_scope.meanKlToTarget}} | {{stat:e1-paraphrase.temperatureScaled.byClass.out_of_scope.meanKlToTarget}} |
| ambiguous | accuracy | {{stat:e1-calibration.temperatureScaled.byClass.ambiguous.accuracy}} | {{stat:e1-shuffled.temperatureScaled.byClass.ambiguous.accuracy}} | {{stat:e1-paraphrase.temperatureScaled.byClass.ambiguous.accuracy}} |
| ambiguous | confidence | {{stat:e1-calibration.temperatureScaled.byClass.ambiguous.meanConfidence}} | {{stat:e1-shuffled.temperatureScaled.byClass.ambiguous.meanConfidence}} | {{stat:e1-paraphrase.temperatureScaled.byClass.ambiguous.meanConfidence}} |
| ambiguous | KL | {{stat:e1-calibration.temperatureScaled.byClass.ambiguous.meanKlToTarget}} | {{stat:e1-shuffled.temperatureScaled.byClass.ambiguous.meanKlToTarget}} | {{stat:e1-paraphrase.temperatureScaled.byClass.ambiguous.meanKlToTarget}} |
| all | mean KL | {{stat:e1-calibration.temperatureScaled.meanKlToTarget}} | {{stat:e1-shuffled.temperatureScaled.meanKlToTarget}} | {{stat:e1-paraphrase.temperatureScaled.meanKlToTarget}} |
| all | ladder holds | {{stat:e1-calibration.confidenceLadderHolds}} | {{stat:e1-shuffled.confidenceLadderHolds}} | {{stat:e1-paraphrase.confidenceLadderHolds}} |

Shuffling changes little overall (mean KL unchanged) and slightly
improves the ambiguous class, so the first result was not letter or
position memorisation. It does move the underspecified class: defer mass
falls and the student routes vague-but-in-area messages to the area
capability more decisively — the same direction the auditor took (§6),
and the platform's dispatcher semantics, but further from the 0.5/0.5
target; we report it rather than tune it away.

**E8 passes.** On text rewritten by a third family the ladder holds with
the same ordering, at a modest and honestly located cost: ambiguous-class
accuracy within the label support falls to
{{stat:e1-paraphrase.temperatureScaled.byClass.ambiguous.accuracy}}
(from {{stat:e1-shuffled.temperatureScaled.byClass.ambiguous.accuracy}};
untrained base
{{stat:e1-base.raw.byClass.ambiguous.accuracy}}) and out-of-scope defer
mass to
{{stat:e1-paraphrase.temperatureScaled.byClass.out_of_scope.meanDeferMass}}.
Clear and underspecified accuracy are unchanged (underspecified KL rises
with confidence, as under shuffling). Part of the
out-of-scope loss belongs to the rewriter rather than the student: a
request that matches nothing in the roster can, when rephrased, drift
toward sounding like something in it. The control rules out one shortcut
— learning the generator's phrasing of each class — and it is the
shortcut we consider most likely; it does not exhaust recipe artifacts
(a cross-family regenerated split, §11, is the thorough version). Without
it the E1 numbers would not distinguish the two.

**Ambiguity-heavy mix and the hard-label ablation (benchmark-v1).** The
held-out split of the first dataset is frozen as *benchmark-v1*
({{stat:bench-v1/base/original.records}} records; hashes in its
manifest) so that a regenerated dataset is compared on the same rows. A
second dataset, *v2*, regenerates the scenarios over the same
{{stat:worlds-enriched.enrichedTotal}} worlds with the per-organization
mix changed from 5/3/1/1 to 4/5/1/2 (clear / ambiguous / out-of-scope /
underspecified); the generator ran at low reasoning effort and the auditor
agreed with {{manifest:05-audit-scenarios.fullv2.overallAgreement}} of labels
({{manifest:04-gen-scenarios.fullv2.total}} scenarios,
{{manifest:06-export-training.fullv2.exported}} after assembly). Four models are
scored on benchmark-v1 under option shuffling (the canonical variant); the
hard-label model is the ablation of §7: same rows, same organization
splits, same shuffling, same checkpoint rule and budget, the target
replaced by a one-hot on the SFT export's deterministic choice (split
targets broken by a seeded hash of the scenario id, recorded in the run
manifest). Temperature-scaled except the base.

**Table 2:** Five models on benchmark-v1 under option shuffling. Temperature-scaled except the base.

| Class | Metric | untrained base | v1 mix, soft | v2 mix, soft (canonical) | v2 mix, hard labels | v2 mix, six industries held out |
|---|---|---|---|---|---|---|
| clear | accuracy | {{stat:bench-v1/base/shuffled.raw.byClass.clear.accuracy}} | {{stat:bench-v1/qwen15b-full-shuf/shuffled.temperatureScaled.byClass.clear.accuracy}} | {{stat:bench-v1/qwen15b-fullv2-shuf/shuffled.temperatureScaled.byClass.clear.accuracy}} | {{stat:bench-v1/qwen15b-fullv2-hard/shuffled.temperatureScaled.byClass.clear.accuracy}} | {{stat:bench-v1/qwen15b-fullv2-e2-shuf/shuffled.temperatureScaled.byClass.clear.accuracy}} |
| clear | confidence | {{stat:bench-v1/base/shuffled.raw.byClass.clear.meanConfidence}} | {{stat:bench-v1/qwen15b-full-shuf/shuffled.temperatureScaled.byClass.clear.meanConfidence}} | {{stat:bench-v1/qwen15b-fullv2-shuf/shuffled.temperatureScaled.byClass.clear.meanConfidence}} | {{stat:bench-v1/qwen15b-fullv2-hard/shuffled.temperatureScaled.byClass.clear.meanConfidence}} | {{stat:bench-v1/qwen15b-fullv2-e2-shuf/shuffled.temperatureScaled.byClass.clear.meanConfidence}} |
| clear | KL | {{stat:bench-v1/base/shuffled.raw.byClass.clear.meanKlToTarget}} | {{stat:bench-v1/qwen15b-full-shuf/shuffled.temperatureScaled.byClass.clear.meanKlToTarget}} | {{stat:bench-v1/qwen15b-fullv2-shuf/shuffled.temperatureScaled.byClass.clear.meanKlToTarget}} | {{stat:bench-v1/qwen15b-fullv2-hard/shuffled.temperatureScaled.byClass.clear.meanKlToTarget}} | {{stat:bench-v1/qwen15b-fullv2-e2-shuf/shuffled.temperatureScaled.byClass.clear.meanKlToTarget}} |
| underspecified | confidence | {{stat:bench-v1/base/shuffled.raw.byClass.underspecified.meanConfidence}} | {{stat:bench-v1/qwen15b-full-shuf/shuffled.temperatureScaled.byClass.underspecified.meanConfidence}} | {{stat:bench-v1/qwen15b-fullv2-shuf/shuffled.temperatureScaled.byClass.underspecified.meanConfidence}} | {{stat:bench-v1/qwen15b-fullv2-hard/shuffled.temperatureScaled.byClass.underspecified.meanConfidence}} | {{stat:bench-v1/qwen15b-fullv2-e2-shuf/shuffled.temperatureScaled.byClass.underspecified.meanConfidence}} |
| underspecified | defer mass | {{stat:bench-v1/base/shuffled.raw.byClass.underspecified.meanDeferMass}} | {{stat:bench-v1/qwen15b-full-shuf/shuffled.temperatureScaled.byClass.underspecified.meanDeferMass}} | {{stat:bench-v1/qwen15b-fullv2-shuf/shuffled.temperatureScaled.byClass.underspecified.meanDeferMass}} | {{stat:bench-v1/qwen15b-fullv2-hard/shuffled.temperatureScaled.byClass.underspecified.meanDeferMass}} | {{stat:bench-v1/qwen15b-fullv2-e2-shuf/shuffled.temperatureScaled.byClass.underspecified.meanDeferMass}} |
| underspecified | KL | {{stat:bench-v1/base/shuffled.raw.byClass.underspecified.meanKlToTarget}} | {{stat:bench-v1/qwen15b-full-shuf/shuffled.temperatureScaled.byClass.underspecified.meanKlToTarget}} | {{stat:bench-v1/qwen15b-fullv2-shuf/shuffled.temperatureScaled.byClass.underspecified.meanKlToTarget}} | {{stat:bench-v1/qwen15b-fullv2-hard/shuffled.temperatureScaled.byClass.underspecified.meanKlToTarget}} | {{stat:bench-v1/qwen15b-fullv2-e2-shuf/shuffled.temperatureScaled.byClass.underspecified.meanKlToTarget}} |
| out-of-scope | defer mass | {{stat:bench-v1/base/shuffled.raw.byClass.out_of_scope.meanDeferMass}} | {{stat:bench-v1/qwen15b-full-shuf/shuffled.temperatureScaled.byClass.out_of_scope.meanDeferMass}} | {{stat:bench-v1/qwen15b-fullv2-shuf/shuffled.temperatureScaled.byClass.out_of_scope.meanDeferMass}} | {{stat:bench-v1/qwen15b-fullv2-hard/shuffled.temperatureScaled.byClass.out_of_scope.meanDeferMass}} | {{stat:bench-v1/qwen15b-fullv2-e2-shuf/shuffled.temperatureScaled.byClass.out_of_scope.meanDeferMass}} |
| out-of-scope | KL | {{stat:bench-v1/base/shuffled.raw.byClass.out_of_scope.meanKlToTarget}} | {{stat:bench-v1/qwen15b-full-shuf/shuffled.temperatureScaled.byClass.out_of_scope.meanKlToTarget}} | {{stat:bench-v1/qwen15b-fullv2-shuf/shuffled.temperatureScaled.byClass.out_of_scope.meanKlToTarget}} | {{stat:bench-v1/qwen15b-fullv2-hard/shuffled.temperatureScaled.byClass.out_of_scope.meanKlToTarget}} | {{stat:bench-v1/qwen15b-fullv2-e2-shuf/shuffled.temperatureScaled.byClass.out_of_scope.meanKlToTarget}} |
| ambiguous | accuracy | {{stat:bench-v1/base/shuffled.raw.byClass.ambiguous.accuracy}} | {{stat:bench-v1/qwen15b-full-shuf/shuffled.temperatureScaled.byClass.ambiguous.accuracy}} | {{stat:bench-v1/qwen15b-fullv2-shuf/shuffled.temperatureScaled.byClass.ambiguous.accuracy}} | {{stat:bench-v1/qwen15b-fullv2-hard/shuffled.temperatureScaled.byClass.ambiguous.accuracy}} | {{stat:bench-v1/qwen15b-fullv2-e2-shuf/shuffled.temperatureScaled.byClass.ambiguous.accuracy}} |
| ambiguous | confidence | {{stat:bench-v1/base/shuffled.raw.byClass.ambiguous.meanConfidence}} | {{stat:bench-v1/qwen15b-full-shuf/shuffled.temperatureScaled.byClass.ambiguous.meanConfidence}} | {{stat:bench-v1/qwen15b-fullv2-shuf/shuffled.temperatureScaled.byClass.ambiguous.meanConfidence}} | {{stat:bench-v1/qwen15b-fullv2-hard/shuffled.temperatureScaled.byClass.ambiguous.meanConfidence}} | {{stat:bench-v1/qwen15b-fullv2-e2-shuf/shuffled.temperatureScaled.byClass.ambiguous.meanConfidence}} |
| ambiguous | KL | {{stat:bench-v1/base/shuffled.raw.byClass.ambiguous.meanKlToTarget}} | {{stat:bench-v1/qwen15b-full-shuf/shuffled.temperatureScaled.byClass.ambiguous.meanKlToTarget}} | {{stat:bench-v1/qwen15b-fullv2-shuf/shuffled.temperatureScaled.byClass.ambiguous.meanKlToTarget}} | {{stat:bench-v1/qwen15b-fullv2-hard/shuffled.temperatureScaled.byClass.ambiguous.meanKlToTarget}} | {{stat:bench-v1/qwen15b-fullv2-e2-shuf/shuffled.temperatureScaled.byClass.ambiguous.meanKlToTarget}} |
| all | mean KL | {{stat:bench-v1/base/shuffled.raw.meanKlToTarget}} | {{stat:bench-v1/qwen15b-full-shuf/shuffled.temperatureScaled.meanKlToTarget}} | {{stat:bench-v1/qwen15b-fullv2-shuf/shuffled.temperatureScaled.meanKlToTarget}} | {{stat:bench-v1/qwen15b-fullv2-hard/shuffled.temperatureScaled.meanKlToTarget}} | {{stat:bench-v1/qwen15b-fullv2-e2-shuf/shuffled.temperatureScaled.meanKlToTarget}} |
| all | fitted T | 1.0 | {{stat:bench-v1/qwen15b-full-shuf/shuffled.temperature}} | {{stat:bench-v1/qwen15b-fullv2-shuf/shuffled.temperature}} | {{stat:bench-v1/qwen15b-fullv2-hard/shuffled.temperature}} | {{stat:bench-v1/qwen15b-fullv2-e2-shuf/shuffled.temperature}} |

Three readings. First, the ambiguity-heavy mix helps where it was meant
to and costs a little where it was not: on the same rows, underspecified
defer mass returns toward its 0.5 target and its KL halves, ambiguous KL
falls, clear-class confidence drops a few points. Second, distribution
targets halve mean KL against hard labels and leave little for
post-hoc temperature to do: the hard-label model fits T =
{{stat:bench-v1/qwen15b-fullv2-hard/shuffled.temperature}} (badly
overconfident raw) where the canonical model fits
{{stat:bench-v1/qwen15b-fullv2-shuf/shuffled.temperature}}. The direct effect
is on the class whose hard collapse is *biased*: underspecified always
collapses to the area capability, so the hard model never learns to
defer there (defer mass
{{stat:bench-v1/qwen15b-fullv2-hard/shuffled.temperatureScaled.byClass.underspecified.meanDeferMass}}
against
{{stat:bench-v1/qwen15b-fullv2-shuf/shuffled.temperatureScaled.byClass.underspecified.meanDeferMass}}).
Out-of-scope has a one-hot defer target under both objectives, so no
uncertainty is destroyed there; its weaker defer mass under hard labels
({{stat:bench-v1/qwen15b-fullv2-hard/shuffled.temperatureScaled.byClass.out_of_scope.meanDeferMass}}
against
{{stat:bench-v1/qwen15b-fullv2-shuf/shuffled.temperatureScaled.byClass.out_of_scope.meanDeferMass}})
is a collateral effect — the distribution-target model learns deferral as
a graded behaviour from the underspecified rows and applies it more
reliably where deferral is the whole answer.
Third, and reported because it qualifies the headline: on the ambiguous
class the hard-label model with a *random* tie-break is a strong control
— accuracy
{{stat:bench-v1/qwen15b-fullv2-hard/shuffled.temperatureScaled.byClass.ambiguous.accuracy}},
confidence
{{stat:bench-v1/qwen15b-fullv2-hard/shuffled.temperatureScaled.byClass.ambiguous.meanConfidence}}
after scaling. The seeded tie-break puts half of the ambiguous rows on
each option, so population-level label noise teaches a near-split even
from one-hot rows. The advantage of per-row distribution targets is
therefore precise where the collapse is biased, not where it is random:
distribution targets preserve per-example uncertainty semantics without
relying on population-level label noise, with a collateral gain in
deferral where deferral is the whole answer; and temperature scaling has
little left to correct for the distribution-target model (seed variance
below gives the range).

**Seed variance.** The canonical recipe was trained three times (seeds
42, 43, 44) and each student scored on benchmark-v1 under shuffling. Mean
KL to target is {{stat:bench-v1/seeds-fullv2-shuf.temperatureScaled.meanKlToTarget.mean}} (min
{{stat:bench-v1/seeds-fullv2-shuf.temperatureScaled.meanKlToTarget.min}}, max
{{stat:bench-v1/seeds-fullv2-shuf.temperatureScaled.meanKlToTarget.max}}); ambiguous-class
accuracy {{stat:bench-v1/seeds-fullv2-shuf.temperatureScaled.byClass.ambiguous.accuracy.mean}} (min
{{stat:bench-v1/seeds-fullv2-shuf.temperatureScaled.byClass.ambiguous.accuracy.min}}, max
{{stat:bench-v1/seeds-fullv2-shuf.temperatureScaled.byClass.ambiguous.accuracy.max}}) at confidence
{{stat:bench-v1/seeds-fullv2-shuf.temperatureScaled.byClass.ambiguous.meanConfidence.mean}}; the ladder
holds in every run; clear-class expected calibration error is
{{stat:bench-v1/seeds-fullv2-shuf.temperatureScaled.eceClear.min}} to
{{stat:bench-v1/seeds-fullv2-shuf.temperatureScaled.eceClear.max}}. The
noisiest cell is underspecified defer mass
({{stat:bench-v1/seeds-fullv2-shuf.temperatureScaled.byClass.underspecified.meanDeferMass.min}} to
{{stat:bench-v1/seeds-fullv2-shuf.temperatureScaled.byClass.underspecified.meanDeferMass.max}}). The
fitted temperature varies more than the metrics do — from
{{stat:bench-v1/seeds-fullv2-shuf.temperature.min}} to {{stat:bench-v1/seeds-fullv2-shuf.temperature.max}} — and
applying it moves mean KL by {{stat:bench-v1/seeds-fullv2-shuf.scaledMinusRawMeanKl.mean}} on
average (raw is marginally better in two of three runs). The claim we
make is therefore not that the fitted temperature is 1 but that
temperature scaling changes construction-relative KL by about a
hundredth either way; the hard-label model's
{{stat:bench-v1/qwen15b-fullv2-hard/shuffled.temperature}} sits outside
the seed range.

Under paraphrase the same ordering holds with a wider out-of-scope gap
(hard-label defer mass
{{stat:bench-v1/qwen15b-fullv2-hard/paraphrased.temperatureScaled.byClass.out_of_scope.meanDeferMass}}
against
{{stat:bench-v1/qwen15b-fullv2-shuf/paraphrased.temperatureScaled.byClass.out_of_scope.meanDeferMass}}
for the canonical model; ambiguous accuracy
{{stat:bench-v1/qwen15b-fullv2-hard/paraphrased.temperatureScaled.byClass.ambiguous.accuracy}}
against
{{stat:bench-v1/qwen15b-fullv2-shuf/paraphrased.temperatureScaled.byClass.ambiguous.accuracy}}).
On its own held-out split (*benchmark-v2*,
{{stat:bench-v2/qwen15b-fullv2-shuf/shuffled.records}} records, 58% of
them with split targets) the canonical model reaches ambiguous accuracy
{{stat:bench-v2/qwen15b-fullv2-shuf/shuffled.temperatureScaled.byClass.ambiguous.accuracy}}
against
{{stat:bench-v2/base/shuffled.raw.byClass.ambiguous.accuracy}} for the
base; the base's higher ambiguous accuracy there than on v1
({{stat:bench-v1/base/shuffled.raw.byClass.ambiguous.accuracy}}) says
the low-effort generator wrote somewhat easier ambiguous cases, which is
why the frozen v1 comparison leads.

**E2: held-out industries.** The v2 dataset is re-exported with
{{manifest:06-export-training.fullv2-e2.holdoutOrgs}} organizations from
six TOL 2025 two-digit classes (chosen deterministically by a seeded hash
over classes with at least five organizations; classes and counts are in
the export manifest) removed from train, val and test and placed in a
fourth split, *unseen*. A student trained on the remaining organizations
with the canonical recipe is scored on held-out organizations from seen
industries, on the unseen industries, and on the unseen industries
rewritten by the E8 paraphraser. Temperature-scaled except the base; the
fitted temperature on this run is {{stat:e2/unseen.temperature}}, higher
than the canonical model's, and the raw numbers sit closer to target on
the ambiguous class (raw confidence
{{stat:e2/unseen.raw.byClass.ambiguous.meanConfidence}} against the 0.5
target), which we attribute to the smaller validation split the
temperature is fitted on.

**Table 3:** E2, held-out industries: the student trained without six industry classes, scored on seen industries, unseen industries and paraphrased unseen industries, with the untrained base for reference.

| Class | Metric | seen industries | unseen industries | unseen, paraphrased | base on unseen |
|---|---|---|---|---|---|
| clear | accuracy | {{stat:e2/seen.temperatureScaled.byClass.clear.accuracy}} | {{stat:e2/unseen.temperatureScaled.byClass.clear.accuracy}} | {{stat:e2/unseen-para.temperatureScaled.byClass.clear.accuracy}} | {{stat:e2/unseen-base.raw.byClass.clear.accuracy}} |
| clear | KL | {{stat:e2/seen.temperatureScaled.byClass.clear.meanKlToTarget}} | {{stat:e2/unseen.temperatureScaled.byClass.clear.meanKlToTarget}} | {{stat:e2/unseen-para.temperatureScaled.byClass.clear.meanKlToTarget}} | {{stat:e2/unseen-base.raw.byClass.clear.meanKlToTarget}} |
| underspecified | defer mass | {{stat:e2/seen.temperatureScaled.byClass.underspecified.meanDeferMass}} | {{stat:e2/unseen.temperatureScaled.byClass.underspecified.meanDeferMass}} | {{stat:e2/unseen-para.temperatureScaled.byClass.underspecified.meanDeferMass}} | {{stat:e2/unseen-base.raw.byClass.underspecified.meanDeferMass}} |
| underspecified | KL | {{stat:e2/seen.temperatureScaled.byClass.underspecified.meanKlToTarget}} | {{stat:e2/unseen.temperatureScaled.byClass.underspecified.meanKlToTarget}} | {{stat:e2/unseen-para.temperatureScaled.byClass.underspecified.meanKlToTarget}} | {{stat:e2/unseen-base.raw.byClass.underspecified.meanKlToTarget}} |
| out-of-scope | defer mass | {{stat:e2/seen.temperatureScaled.byClass.out_of_scope.meanDeferMass}} | {{stat:e2/unseen.temperatureScaled.byClass.out_of_scope.meanDeferMass}} | {{stat:e2/unseen-para.temperatureScaled.byClass.out_of_scope.meanDeferMass}} | {{stat:e2/unseen-base.raw.byClass.out_of_scope.meanDeferMass}} |
| out-of-scope | KL | {{stat:e2/seen.temperatureScaled.byClass.out_of_scope.meanKlToTarget}} | {{stat:e2/unseen.temperatureScaled.byClass.out_of_scope.meanKlToTarget}} | {{stat:e2/unseen-para.temperatureScaled.byClass.out_of_scope.meanKlToTarget}} | {{stat:e2/unseen-base.raw.byClass.out_of_scope.meanKlToTarget}} |
| ambiguous | accuracy | {{stat:e2/seen.temperatureScaled.byClass.ambiguous.accuracy}} | {{stat:e2/unseen.temperatureScaled.byClass.ambiguous.accuracy}} | {{stat:e2/unseen-para.temperatureScaled.byClass.ambiguous.accuracy}} | {{stat:e2/unseen-base.raw.byClass.ambiguous.accuracy}} |
| ambiguous | confidence | {{stat:e2/seen.temperatureScaled.byClass.ambiguous.meanConfidence}} | {{stat:e2/unseen.temperatureScaled.byClass.ambiguous.meanConfidence}} | {{stat:e2/unseen-para.temperatureScaled.byClass.ambiguous.meanConfidence}} | {{stat:e2/unseen-base.raw.byClass.ambiguous.meanConfidence}} |
| ambiguous | KL | {{stat:e2/seen.temperatureScaled.byClass.ambiguous.meanKlToTarget}} | {{stat:e2/unseen.temperatureScaled.byClass.ambiguous.meanKlToTarget}} | {{stat:e2/unseen-para.temperatureScaled.byClass.ambiguous.meanKlToTarget}} | {{stat:e2/unseen-base.raw.byClass.ambiguous.meanKlToTarget}} |
| all | records | {{stat:e2/seen.records}} | {{stat:e2/unseen.records}} | {{stat:e2/unseen-para.records}} | {{stat:e2/unseen-base.records}} |
| all | mean KL | {{stat:e2/seen.temperatureScaled.meanKlToTarget}} | {{stat:e2/unseen.temperatureScaled.meanKlToTarget}} | {{stat:e2/unseen-para.temperatureScaled.meanKlToTarget}} | {{stat:e2/unseen-base.raw.meanKlToTarget}} |
| all | ladder holds | {{stat:e2/seen.confidenceLadderHolds}} | {{stat:e2/unseen.confidenceLadderHolds}} | {{stat:e2/unseen-para.confidenceLadderHolds}} | {{stat:e2/unseen-base.confidenceLadderHolds}} |

We observe no material gap in this experiment: organizations from
industries absent from training score within the run-to-run variation we
have seen of seen-industry organizations on every class; on benchmark-v1
the same student (fifth column of the table above) matches the canonical
model despite training on
{{manifest:06-export-training.fullv2-e2.holdoutOrgs}} fewer organizations, and the paraphrase cost on unseen text is the same modest cost as
on benchmark-v1. This is one run without intervals (§10); read as
evidence that construction-relative calibration is carried by the
structure of the decision rather than by industry vocabulary, not as a
bound on the gap.

**E3, architecture rung: a bidirectional encoder.** The size ladder
(§8) varies the student within one architecture; a cheaper first rung asks
whether the objective needs a decoder at all. The same records, targets,
shuffling, splits and metrics are trained into ModernBERT-base [17] (149M
parameters, full fine-tune, bf16 forward, fp32 weights, three epochs) in
the standard multiple-choice formulation: one sequence per candidate,
the rendered prompt followed by `Candidate: <id>`, scored at the first
token, softmax over the row's candidates, KL to the same target. Sixteen
minutes on one consumer GPU. Scored on benchmark-v1 next to the canonical
decoder:

**Table 4:** E3 architecture rung: the canonical 1.5B decoder and the 149M encoder on benchmark-v1, shuffled and paraphrased. Temperature-scaled.

| Class | Metric | decoder 1.5B, shuffled | encoder 149M, shuffled | decoder 1.5B, paraphrased | encoder 149M, paraphrased |
|---|---|---|---|---|---|
| clear | accuracy | {{stat:bench-v1/qwen15b-fullv2-shuf/shuffled.temperatureScaled.byClass.clear.accuracy}} | {{stat:bench-v1/modernbert-pairs-fullv2-shuf/shuffled.temperatureScaled.byClass.clear.accuracy}} | {{stat:bench-v1/qwen15b-fullv2-shuf/paraphrased.temperatureScaled.byClass.clear.accuracy}} | {{stat:bench-v1/modernbert-pairs-fullv2-shuf/paraphrased.temperatureScaled.byClass.clear.accuracy}} |
| clear | confidence | {{stat:bench-v1/qwen15b-fullv2-shuf/shuffled.temperatureScaled.byClass.clear.meanConfidence}} | {{stat:bench-v1/modernbert-pairs-fullv2-shuf/shuffled.temperatureScaled.byClass.clear.meanConfidence}} | {{stat:bench-v1/qwen15b-fullv2-shuf/paraphrased.temperatureScaled.byClass.clear.meanConfidence}} | {{stat:bench-v1/modernbert-pairs-fullv2-shuf/paraphrased.temperatureScaled.byClass.clear.meanConfidence}} |
| underspecified | defer mass | {{stat:bench-v1/qwen15b-fullv2-shuf/shuffled.temperatureScaled.byClass.underspecified.meanDeferMass}} | {{stat:bench-v1/modernbert-pairs-fullv2-shuf/shuffled.temperatureScaled.byClass.underspecified.meanDeferMass}} | {{stat:bench-v1/qwen15b-fullv2-shuf/paraphrased.temperatureScaled.byClass.underspecified.meanDeferMass}} | {{stat:bench-v1/modernbert-pairs-fullv2-shuf/paraphrased.temperatureScaled.byClass.underspecified.meanDeferMass}} |
| underspecified | KL | {{stat:bench-v1/qwen15b-fullv2-shuf/shuffled.temperatureScaled.byClass.underspecified.meanKlToTarget}} | {{stat:bench-v1/modernbert-pairs-fullv2-shuf/shuffled.temperatureScaled.byClass.underspecified.meanKlToTarget}} | {{stat:bench-v1/qwen15b-fullv2-shuf/paraphrased.temperatureScaled.byClass.underspecified.meanKlToTarget}} | {{stat:bench-v1/modernbert-pairs-fullv2-shuf/paraphrased.temperatureScaled.byClass.underspecified.meanKlToTarget}} |
| out-of-scope | defer mass | {{stat:bench-v1/qwen15b-fullv2-shuf/shuffled.temperatureScaled.byClass.out_of_scope.meanDeferMass}} | {{stat:bench-v1/modernbert-pairs-fullv2-shuf/shuffled.temperatureScaled.byClass.out_of_scope.meanDeferMass}} | {{stat:bench-v1/qwen15b-fullv2-shuf/paraphrased.temperatureScaled.byClass.out_of_scope.meanDeferMass}} | {{stat:bench-v1/modernbert-pairs-fullv2-shuf/paraphrased.temperatureScaled.byClass.out_of_scope.meanDeferMass}} |
| ambiguous | accuracy | {{stat:bench-v1/qwen15b-fullv2-shuf/shuffled.temperatureScaled.byClass.ambiguous.accuracy}} | {{stat:bench-v1/modernbert-pairs-fullv2-shuf/shuffled.temperatureScaled.byClass.ambiguous.accuracy}} | {{stat:bench-v1/qwen15b-fullv2-shuf/paraphrased.temperatureScaled.byClass.ambiguous.accuracy}} | {{stat:bench-v1/modernbert-pairs-fullv2-shuf/paraphrased.temperatureScaled.byClass.ambiguous.accuracy}} |
| ambiguous | confidence | {{stat:bench-v1/qwen15b-fullv2-shuf/shuffled.temperatureScaled.byClass.ambiguous.meanConfidence}} | {{stat:bench-v1/modernbert-pairs-fullv2-shuf/shuffled.temperatureScaled.byClass.ambiguous.meanConfidence}} | {{stat:bench-v1/qwen15b-fullv2-shuf/paraphrased.temperatureScaled.byClass.ambiguous.meanConfidence}} | {{stat:bench-v1/modernbert-pairs-fullv2-shuf/paraphrased.temperatureScaled.byClass.ambiguous.meanConfidence}} |
| ambiguous | KL | {{stat:bench-v1/qwen15b-fullv2-shuf/shuffled.temperatureScaled.byClass.ambiguous.meanKlToTarget}} | {{stat:bench-v1/modernbert-pairs-fullv2-shuf/shuffled.temperatureScaled.byClass.ambiguous.meanKlToTarget}} | {{stat:bench-v1/qwen15b-fullv2-shuf/paraphrased.temperatureScaled.byClass.ambiguous.meanKlToTarget}} | {{stat:bench-v1/modernbert-pairs-fullv2-shuf/paraphrased.temperatureScaled.byClass.ambiguous.meanKlToTarget}} |
| all | mean KL | {{stat:bench-v1/qwen15b-fullv2-shuf/shuffled.temperatureScaled.meanKlToTarget}} | {{stat:bench-v1/modernbert-pairs-fullv2-shuf/shuffled.temperatureScaled.meanKlToTarget}} | {{stat:bench-v1/qwen15b-fullv2-shuf/paraphrased.temperatureScaled.meanKlToTarget}} | {{stat:bench-v1/modernbert-pairs-fullv2-shuf/paraphrased.temperatureScaled.meanKlToTarget}} |
| all | fitted T | {{stat:bench-v1/qwen15b-fullv2-shuf/shuffled.temperature}} | {{stat:bench-v1/modernbert-pairs-fullv2-shuf/shuffled.temperature}} | {{stat:bench-v1/qwen15b-fullv2-shuf/paraphrased.temperature}} | {{stat:bench-v1/modernbert-pairs-fullv2-shuf/paraphrased.temperature}} |
| all | ladder holds | {{stat:bench-v1/qwen15b-fullv2-shuf/shuffled.confidenceLadderHolds}} | {{stat:bench-v1/modernbert-pairs-fullv2-shuf/shuffled.confidenceLadderHolds}} | {{stat:bench-v1/qwen15b-fullv2-shuf/paraphrased.confidenceLadderHolds}} | {{stat:bench-v1/modernbert-pairs-fullv2-shuf/paraphrased.confidenceLadderHolds}} |

The target structure transfers: the ladder holds, out-of-scope defers,
underspecified defer mass matches the decoder's, and the encoder reaches
about {{stat:bench-v1/modernbert-pairs-fullv2-shuf/shuffled.temperatureScaled.meanKlToTarget}} mean KL against the
decoder's {{stat:bench-v1/qwen15b-fullv2-shuf/shuffled.temperatureScaled.meanKlToTarget}} with a tenth
of the parameters and no pretrained instruction following. What it loses
is concentrated where the decision needs reading rather than matching:
ambiguous support accuracy and, under paraphrase, out-of-scope defer mass
and ambiguous accuracy fall further than the decoder's, the E8 signature
of a model that leans more on surface form. A single-sequence encoder
variant (one pass over the whole prompt, scored at the option markers)
is kept in the code for the record; its first run coincided with a
memory-spill fault and is not reported. One run, no intervals.

**E3, size ladder.** The same recipe on Qwen2.5-0.5B-Instruct and on
Gemma 4 E2B (LoRA, three epochs, shuffled) next to the encoder rung and
the canonical 1.5B student, all on benchmark-v1 under shuffling,
temperature-scaled. Gemma 4 E2B shares the generator's family (§8) and
is read with that caveat; its parameter count in memory is about 5B,
with roughly 2B active per token.

**Table 5:** E3 size ladder on benchmark-v1 under option shuffling; the last two rows are the paraphrased variant. Temperature-scaled.

| Class | Metric | encoder 149M | Qwen2.5-0.5B | Gemma 4 E2B (same family as generator) | Qwen2.5-1.5B (canonical) |
|---|---|---|---|---|---|
| all | mean KL | {{stat:bench-v1/modernbert-pairs-fullv2-shuf/shuffled.temperatureScaled.meanKlToTarget}} | {{stat:bench-v1/qwen05b-fullv2-shuf/shuffled.temperatureScaled.meanKlToTarget}} | {{stat:bench-v1/gemma4e2b-fullv2-shuf/shuffled.temperatureScaled.meanKlToTarget}} | {{stat:bench-v1/qwen15b-fullv2-shuf/shuffled.temperatureScaled.meanKlToTarget}} |
| clear | accuracy | {{stat:bench-v1/modernbert-pairs-fullv2-shuf/shuffled.temperatureScaled.byClass.clear.accuracy}} | {{stat:bench-v1/qwen05b-fullv2-shuf/shuffled.temperatureScaled.byClass.clear.accuracy}} | {{stat:bench-v1/gemma4e2b-fullv2-shuf/shuffled.temperatureScaled.byClass.clear.accuracy}} | {{stat:bench-v1/qwen15b-fullv2-shuf/shuffled.temperatureScaled.byClass.clear.accuracy}} |
| clear | confidence | {{stat:bench-v1/modernbert-pairs-fullv2-shuf/shuffled.temperatureScaled.byClass.clear.meanConfidence}} | {{stat:bench-v1/qwen05b-fullv2-shuf/shuffled.temperatureScaled.byClass.clear.meanConfidence}} | {{stat:bench-v1/gemma4e2b-fullv2-shuf/shuffled.temperatureScaled.byClass.clear.meanConfidence}} | {{stat:bench-v1/qwen15b-fullv2-shuf/shuffled.temperatureScaled.byClass.clear.meanConfidence}} |
| underspecified | defer mass | {{stat:bench-v1/modernbert-pairs-fullv2-shuf/shuffled.temperatureScaled.byClass.underspecified.meanDeferMass}} | {{stat:bench-v1/qwen05b-fullv2-shuf/shuffled.temperatureScaled.byClass.underspecified.meanDeferMass}} | {{stat:bench-v1/gemma4e2b-fullv2-shuf/shuffled.temperatureScaled.byClass.underspecified.meanDeferMass}} | {{stat:bench-v1/qwen15b-fullv2-shuf/shuffled.temperatureScaled.byClass.underspecified.meanDeferMass}} |
| out-of-scope | defer mass | {{stat:bench-v1/modernbert-pairs-fullv2-shuf/shuffled.temperatureScaled.byClass.out_of_scope.meanDeferMass}} | {{stat:bench-v1/qwen05b-fullv2-shuf/shuffled.temperatureScaled.byClass.out_of_scope.meanDeferMass}} | {{stat:bench-v1/gemma4e2b-fullv2-shuf/shuffled.temperatureScaled.byClass.out_of_scope.meanDeferMass}} | {{stat:bench-v1/qwen15b-fullv2-shuf/shuffled.temperatureScaled.byClass.out_of_scope.meanDeferMass}} |
| ambiguous | accuracy | {{stat:bench-v1/modernbert-pairs-fullv2-shuf/shuffled.temperatureScaled.byClass.ambiguous.accuracy}} | {{stat:bench-v1/qwen05b-fullv2-shuf/shuffled.temperatureScaled.byClass.ambiguous.accuracy}} | {{stat:bench-v1/gemma4e2b-fullv2-shuf/shuffled.temperatureScaled.byClass.ambiguous.accuracy}} | {{stat:bench-v1/qwen15b-fullv2-shuf/shuffled.temperatureScaled.byClass.ambiguous.accuracy}} |
| ambiguous | confidence | {{stat:bench-v1/modernbert-pairs-fullv2-shuf/shuffled.temperatureScaled.byClass.ambiguous.meanConfidence}} | {{stat:bench-v1/qwen05b-fullv2-shuf/shuffled.temperatureScaled.byClass.ambiguous.meanConfidence}} | {{stat:bench-v1/gemma4e2b-fullv2-shuf/shuffled.temperatureScaled.byClass.ambiguous.meanConfidence}} | {{stat:bench-v1/qwen15b-fullv2-shuf/shuffled.temperatureScaled.byClass.ambiguous.meanConfidence}} |
| all | fitted T | {{stat:bench-v1/modernbert-pairs-fullv2-shuf/shuffled.temperature}} | {{stat:bench-v1/qwen05b-fullv2-shuf/shuffled.temperature}} | {{stat:bench-v1/gemma4e2b-fullv2-shuf/shuffled.temperature}} | {{stat:bench-v1/qwen15b-fullv2-shuf/shuffled.temperature}} |
| all | ladder holds | {{stat:bench-v1/modernbert-pairs-fullv2-shuf/shuffled.confidenceLadderHolds}} | {{stat:bench-v1/qwen05b-fullv2-shuf/shuffled.confidenceLadderHolds}} | {{stat:bench-v1/gemma4e2b-fullv2-shuf/shuffled.confidenceLadderHolds}} | {{stat:bench-v1/qwen15b-fullv2-shuf/shuffled.confidenceLadderHolds}} |
| out-of-scope | defer mass, paraphrased | {{stat:bench-v1/modernbert-pairs-fullv2-shuf/paraphrased.temperatureScaled.byClass.out_of_scope.meanDeferMass}} | {{stat:bench-v1/qwen05b-fullv2-shuf/paraphrased.temperatureScaled.byClass.out_of_scope.meanDeferMass}} | {{stat:bench-v1/gemma4e2b-fullv2-shuf/paraphrased.temperatureScaled.byClass.out_of_scope.meanDeferMass}} | {{stat:bench-v1/qwen15b-fullv2-shuf/paraphrased.temperatureScaled.byClass.out_of_scope.meanDeferMass}} |
| ambiguous | accuracy, paraphrased | {{stat:bench-v1/modernbert-pairs-fullv2-shuf/paraphrased.temperatureScaled.byClass.ambiguous.accuracy}} | {{stat:bench-v1/qwen05b-fullv2-shuf/paraphrased.temperatureScaled.byClass.ambiguous.accuracy}} | {{stat:bench-v1/gemma4e2b-fullv2-shuf/paraphrased.temperatureScaled.byClass.ambiguous.accuracy}} | {{stat:bench-v1/qwen15b-fullv2-shuf/paraphrased.temperatureScaled.byClass.ambiguous.accuracy}} |

Mean KL improves monotonically with size within the Qwen family and
every rung keeps the ladder, defers on out-of-scope and holds ambiguous
confidence near the target; what size buys is ambiguous support
accuracy and robustness under paraphrase. The 149M encoder sits within
{{stat:bench-v1/modernbert-pairs-fullv2-shuf/shuffled.temperatureScaled.meanKlToTarget}} −
{{stat:bench-v1/qwen05b-fullv2-shuf/shuffled.temperatureScaled.meanKlToTarget}} of the 0.5B
decoder at a third of the parameters, with no instruction tuning behind
it. The same-family student lands between the two Qwen rungs on the
shuffled variant with no visible advantage on the generator's text, and
under paraphrase its out-of-scope defer mass falls further than any
Qwen rung ({{stat:bench-v1/gemma4e2b-fullv2-shuf/paraphrased.temperatureScaled.byClass.out_of_scope.meanDeferMass}}
against {{stat:bench-v1/qwen15b-fullv2-shuf/paraphrased.temperatureScaled.byClass.out_of_scope.meanDeferMass}}
for the canonical student): the direction the family caveat predicts,
though one run cannot separate family from size or architecture; the
cross-family regenerated split (§11) is the experiment that can. One
run per rung, no intervals.

## 10. Limitations

The central limitation is the synthetic–real gap: calibration is
demonstrated against *constructed* uncertainty, and its transfer to live
traffic is unvalidated until shadow-mode deployment (E5); we make no
claim about real-traffic calibration here. Construction labels are
class-level, not instance-level — an individual "ambiguous" message may
in fact lean toward one reading, which bounds achievable KL — and the
target family itself is coarse: nothing establishes that underspecified
requests are best served by exactly 0.5 capability / 0.5 defer, or
ambiguous ones by exactly 0.5/0.5; E6 is the experiment that would
replace the fixed family with designed distributions. The auditor,
while a different model family from the generator, is itself a language
model with its own biases; agreement is a quality signal, not ground
truth. The auditor and the Qwen students come from the same model
family, so the removal of auditor-rejected clear cases could favour
those students slightly; the Gemma and encoder rungs are not exposed to
this. No human-annotated gold set exists yet: every label is a
construction label. Adversarial inputs (messages that instruct the
router to pick a capability) are untested. The registry grounds industry structure from a single country, and
generated business content inherits the generator's world model within
that frame. E8 controls for the generator's style but not for the
rewriter's: the paraphraser is itself a language model and its rewrites
of out-of-scope requests can lean toward the roster. The canonical recipe
has three seeds (§9); every other result is a single training run
without intervals, and every number re-renders when more runs exist.
"Self-calibration" throughout means the construction-relative sense
defined in §1.

## 11. Future work

Four lines follow directly from what is here. **E6, graded targets**:
the four classes fix the target family at 1.0 and 0.5/0.5. Messages
written for designed distributions beyond those (0.7/0.3, 0.6/0.4,
three-way splits), by dropping or inserting intent cues at known rates,
would turn four regimes into a controlled probability geometry; it is
the experiment most likely to change the paper's scope. **The rest of
the ladder and the cross-family control**: a 7B rung, and a slice of
stage 04 regenerated by a second generator family and held out as its
own test split, on which a same-family student's advantage, if any, can
be measured rather than caveated. **E4, injection resistance**:
adversarial messages instructing the router to pick a specific
capability. **E5, live shadow agreement**: the platform the student was
built for can run served students in shadow mode — several students
score every routed message over the agent's promoted capability roster,
the results are recorded beside what the agent actually did, and
agreement per student and between students is reported; the same
harness contract scores a served model on the frozen benchmark, so a
serving regression is a number, not a suspicion. Shadow numbers from
the first pilots, together with a human-reviewed gold set, are the
synthetic-to-real evidence this paper does not yet claim.

## 12. Conclusion

Uncertainty can be put into training data on purpose. When the intended
distribution of every example is fixed before its text is written, a
small student trained against those distributions reproduces them: it
is confident on clear requests, divides its belief on constructed
ambiguity, and defers when nothing in the roster fits. The behaviour
survives option shuffling, a third-family rewrite of the test messages,
industries absent from training and a change of seed, and it carries
over to a 149M encoder at a measurable cost. The hard-label control
locates the benefit: distribution targets matter where collapsing to a
single label is systematically biased, and they leave post-hoc
temperature scaling little to correct. All of this is calibration to
constructed uncertainty. Whether it holds on real traffic is the
question shadow deployment has to answer, and the paper makes no claim
about it.

## Ethics and data statement

Registry data: PRH open data, CC BY 4.0, attribution Finnish Patent and
Registration Office; classification data: Statistics Finland, CC BY 4.0.
Small-company names frequently embed natural persons' names; the world
sampler is therefore identity-free by construction — it never reads names
or business identifiers out of register records, only industry class,
legal form, status and registration year — and generated organizations
carry fictional names and identifiers. The generator, the auditor and
the paraphraser are open-weight models run locally; no proprietary model
API generated, labelled or rewrote any data in this paper.

## AI use statement

This study was conducted as a human-directed, agent-executed, and
machine-verified collaboration — deliberately, as that loop is the paper's
own subject matter. An AI coding agent implemented the pipeline and drafts
this manuscript; the human author set the research questions, made every
design decision (data grounding, language policy, model selection, quality
gates), operates the local training hardware, reviews the results, and
takes full responsibility for all claims. Trust is placed in mechanisms
rather than in either party's prose: labels are fixed by construction
before any text is generated, an independent model audits every scenario,
every LLM request and response in the data pipeline is logged, and this
document is rendered from pipeline outputs by a build that fails on any
number the pipeline did not produce.

## Reproducibility statement

The paper is rendered from pipeline outputs, and the build fails if any
cited number is missing from them. The register stages (pull,
classification tables, frame statistics, world sampling) run with one
command and no model. The model stages — enrichment, scenario
generation, paraphrase, audit, training and evaluation — are one script
each, need a local OpenAI-compatible endpoint serving the open-weight
models named in the manifests and a single 24 GB GPU, and write a
manifest with data hashes and settings. Reproduction from zero is
bounded by two moving externalities, both pinned in manifests: the
registry snapshot date and the generator, auditor and paraphraser model
versions; regenerated text will differ in wording, which is why the
held-out split is frozen as a hashed benchmark.

**Artifact availability.** The pipeline, training, evaluation, harness
and serving code, the frozen benchmarks v1 and v2, and the statistics
and manifests behind every number in this paper are public at
https://github.com/retry-ai/calibrated-decision-models; release v1.0.0
is archived at https://doi.org/10.5281/zenodo.24789721. The raw register
pull, generation logs, organization worlds, full scenario and training
sets, and model weights are not released.

## References

1. TypeSafe. *Introducing System One Models & Jev.* 15 September 2026. https://typesafe.ai/blog/introducing-system-one-models-and-jev (accessed 3 December 2026)
2. Cactus Compute. *Needle 3.* Model card, 2026. https://huggingface.co/Cactus-Compute/needle3 (accessed 3 December 2026)
3. C. Guo, G. Pleiss, Y. Sun, K. Q. Weinberger. *On Calibration of Modern Neural Networks.* ICML 2017.
4. M. P. Naeini, G. Cooper, M. Hauskrecht. *Obtaining Well Calibrated Probabilities Using Bayesian Binning.* AAAI 2015.
5. C. K. Chow. *On Optimum Recognition Error and Reject Tradeoff.* IEEE Transactions on Information Theory, 1970.
6. Y. Geifman, R. El-Yaniv. *Selective Classification for Deep Neural Networks.* NeurIPS 2017.
7. D. Madras, T. Pitassi, R. Zemel. *Predict Responsibly: Improving Fairness and Accuracy by Learning to Defer.* NeurIPS 2018.
8. H. Mozannar, D. Sontag. *Consistent Estimators for Learning to Defer to an Expert.* ICML 2020.
9. G. Hinton, O. Vinyals, J. Dean. *Distilling the Knowledge in a Neural Network.* NeurIPS Deep Learning Workshop, 2015.
10. R. Müller, S. Kornblith, G. Hinton. *When Does Label Smoothing Help?* NeurIPS 2019.
11. L. Zheng et al. *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena.* NeurIPS 2023.
12. J. Gu et al. *A Survey on LLM-as-a-Judge.* arXiv:2411.15594, 2024.
13. E. J. Hu et al. *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022.
14. Qwen Team. *Qwen2.5 Technical Report.* arXiv:2412.15115, 2024.
15. Google DeepMind. *Gemma 4 model card.* 2026. https://ai.google.dev/gemma/docs/core/model_card_4 (accessed 3 December 2026)
16. T. Dettmers, A. Pagnoni, A. Holtzman, L. Zettlemoyer. *QLoRA: Efficient Finetuning of Quantized LLMs.* NeurIPS 2023.
17. B. Warner et al. *Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long Context Finetuning and Inference.* arXiv:2412.13663, 2024.
18. Cloudflare. *Introducing Clef: our open-source decision models, and new RL fine-tuning platform.* 1 October 2026. https://blog.cloudflare.com/clef-decision-models/ (accessed 3 December 2026)
