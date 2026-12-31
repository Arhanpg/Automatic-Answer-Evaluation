# Automatic-Answer-Evaluation — post-roadmap architecture extensions (2027)

**Status:** PROPOSED, append-only architecture horizon. **Current canonical final phase:** 6. Existing roadmaps and ADRs remain authoritative.

## Preservation and adoption rules

Do not renumber, delete, reorder or silently redefine an existing phase. The following additions are proposed only after the current canonical sequence and require owner approval before implementation. They are not completion evidence. Use the local `skill-packs/phase-skill-pack.v1.json` as a selection aid; generic lifecycle IDs are workflow overlays, not numeric phases. Resolve exact skill owner/version/path before use. The most restrictive approval policy wins.

## Proposed phases

### Phase 7 — Ground-truth benchmark registry

Create immutable task datasets with provenance, stratified splits, answer keys/rubrics, versions and privacy/right constraints.

**Exit evidence:** versioned design/contract where relevant, implementation or governance artifact, positive/negative tests, failure/recovery checks, exact commit and reproducible verification record.

### Phase 8 — Deterministic and domain scorer framework

Add pluggable exact-match, numeric, symbolic, rubric and partial-credit scorers with explainable criterion-level results.

**Exit evidence:** versioned design/contract where relevant, implementation or governance artifact, positive/negative tests, failure/recovery checks, exact commit and reproducible verification record.

### Phase 9 — Calibration and uncertainty

Measure grader agreement, false-pass/false-block, confidence calibration and abstention using human gold labels and cross-family secondary judges.

**Exit evidence:** versioned design/contract where relevant, implementation or governance artifact, positive/negative tests, failure/recovery checks, exact commit and reproducible verification record.

### Phase 10 — Human adjudication and appeal workflow

Version reviewer decisions, disagreement resolution, appeal outcomes and audit trail; never silently overwrite prior scores.

**Exit evidence:** versioned design/contract where relevant, implementation or governance artifact, positive/negative tests, failure/recovery checks, exact commit and reproducible verification record.

### Phase 11 — Reusable package and evaluation API

Package stable CLI/library interfaces, typed inputs/outputs, reproducible model settings and environment-aware performance evidence.

**Exit evidence:** versioned design/contract where relevant, implementation or governance artifact, positive/negative tests, failure/recovery checks, exact commit and reproducible verification record.

### Phase 12 — Boss evaluation adapter

Publish an evaluation capability only after quality gates, health and contract tests; retain task/domain rubric ownership in the consumer.

**Exit evidence:** versioned design/contract where relevant, implementation or governance artifact, positive/negative tests, failure/recovery checks, exact commit and reproducible verification record.

## Execution gates

For each phase, audit the latest commit and actual baseline; define scope, dependencies and acceptance tests; design before implementation; preserve domain ownership; run relevant unit, integration, contract, negative, security/rights, cancellation/recovery, performance and domain evaluations; update runbooks and rollback evidence. Mark PASS only with exact commit, toolchain, commands, results and retained artifacts. Boss readiness is a separate gate after standalone quality and contract conformance.

**No automatic deployment, publication, spend, merge or destructive data action is authorized by this proposal.** See the [ecosystem phase and skills adoption programme](https://github.com/Arhanpg/Skills.md-/blob/main/docs/SKILL_ADOPTION_AND_PHASE_EXTENSION_2026-12-31.md) and [shared skill contract architecture](https://github.com/Arhanpg/New-Architecture-/blob/main/docs/SKILL_CONTRACTS_AND_PHASED_ADOPTION_2026-12-31.md).
