# Automatic-Answer-Evaluation — independent capability execution plan

**Date:** 31 December 2026  
**Capability role:** Reusable evaluation/grading methodology and components: rubric-aware scoring, symbolic checks, model evaluation, confidence/abstention and human adjudication. It is not a universal judge for every creative/product domain.

**Status:** adjacent reusable technical capability, not one of the 23 primary specialist/control repositories. This document is a phase plan, not a claim that its phases are complete.

## Phases

### Phase 0 — evidence and benchmark audit

Inventory executable grading paths, datasets, rubrics, tests and every LIVE/SIMULATED/INFERRED/PENDING benchmark. Pin source commit and hardware/runtime evidence.

**Exit gate:** benchmark classes and provenance are explicit; simulated values are never presented as reproduced performance.

### Phase 1 — domain evaluation contracts

Define EvaluationCase, RubricVersion, CriterionResult, EvidenceSpan, Score, Confidence, Abstention and HumanAdjudication schemas.

**Exit gate:** schema fixtures cover exact, partial-credit, open-text and ungradable cases.

### Phase 2 — deterministic/rubric/symbolic baseline

Implement exact checks, question-type routing, rubric criteria and symbolic math where deterministic truth is available.

**Exit gate:** deterministic baseline is tested and remains authority for supported exact/rule-based cases.

### Phase 3 — model-assisted evaluation

Add ML/embedding/RAG/LLM judge only for case types where baseline gaps are demonstrated; require criterion-level evidence spans and structured outputs.

**Exit gate:** model cannot invent criteria/marks; prompt injection and unsupported evidence tests pass.

### Phase 4 — calibration and human adjudication

Add calibration, uncertainty/abstention, reviewer queues, agreement statistics and adjudicated gold labels.

**Exit gate:** reliability/coverage-vs-risk and reviewer-quality metrics are measured.

### Phase 5 — domain adaptation and reusable package

Create separate rubrics/evaluation sets for claims, scripts, UX, video/edit outputs or app tests; reuse evaluator components only when domain-specific fit passes.

**Exit gate:** each domain has its own benchmark and acceptance oracle; exam marks are not transferred to creative quality.

### Phase 6 — integration adapter where needed

Expose evaluation library/CLI first; only add a service wrapper for a real repeated cross-repo runtime need.

**Exit gate:** versioned EvaluationRun schema, dataset hash, rubric/model versions and result provenance pass contract tests.

## Dependencies

New-Architecture EvaluationRun/EvidenceRef contracts; domain-specific dataset and human-review systems.

## Consumers

Brain-Strom claims/ideas, ShortsLM/feature evaluation, UI-UX, Video-Editor, Gameplay QA, Playable Ads and Boss quality registry.

## Architecture and evidence guardrails

A model score is not truth; model agreement does not prove correctness. Keep human adjudication separate. Existing benchmark artifacts marked simulated/scripted cannot be advertised as live results.

## Standalone release gate

A capability is independently usable only after clean install/build, deterministic sample workflow, reproducible results, rights/license review, negative/failure tests, environment/model version capture and an operator runbook. A table or architecture report alone is not runtime evidence.

## Boss integration rule

Keep this as a reusable library/CLI/worker unless a genuine cross-agent runtime need requires a wrapper. A service adapter needs a manifest, health/readiness, typed input/output, cancellation, idempotency, artifact/evidence references and passing contract tests. No capability is `BOSS_READY` until its own evaluation/release gates pass.

## First task

Audit each current benchmark row and label it LIVE, SIMULATED, CALIBRATED, INFERRED or PENDING; then define one reproducible gold evaluation set for a single supported grading task.


### Phase 7 — Evaluator SkillManifest and task-family SkillPacks

**Status:** PLANNED after standalone evaluator interfaces and reproducibility gates.

- Publish SkillManifest for evidence-grounded evaluation; distinguish documentation, evaluator implementation and evaluation status.
- Compose packs for OCR QA, deterministic/rubric scoring, symbolic math, RAG/LLM judging, calibration and expert adjudication.
- Define task-specific exclusions: exam metrics cannot automatically evaluate creative, app or video quality.
- Declare evaluator capability refs and human-review requirement separately from the skill text.

**Exit:** manifests and pack examples validate and missing gold/reference data blocks evaluation claims.

### Phase 8 — Skill evaluation and cross-domain reuse

- Run trigger positive/negative cases and compare baseline, skill-only and composed pack.
- Evaluate calibration, abstention, rubric grounding, evidence span correctness, subgroup performance and cost.
- Create separate domain rubrics before reuse in Brain-Strom, ShortsLM, UI/UX or creative agents.

**Exit:** reusable component claims cite an actual EvaluationRun; simulated benchmarks stay labelled and no cross-domain score transfer is made without validation.


## SkillPack and future architecture references

- [Repository phase SkillPack](../skill-packs/phase-skill-pack.v1.json)
- [Append-only post-roadmap architecture extensions](POST_ROADMAP_ARCHITECTURE_EXTENSIONS_2027.md)
- [Central skill adoption and governance programme](https://github.com/Arhanpg/Skills.md-/blob/main/docs/SKILL_ADOPTION_AND_PHASE_EXTENSION_2026-12-31.md)

The SkillPack is a phase-selection overlay, not proof of runtime skill loading or callable capability readiness. Preserve the canonical phase numbering above.
