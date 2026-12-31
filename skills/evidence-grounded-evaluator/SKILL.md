---
name: evidence-grounded-evaluator
description: Evaluate answers and model outputs with versioned rubrics, deterministic and symbolic baselines, evidence spans, calibrated uncertainty, abstention and expert adjudication.
---

# Evidence-Grounded Evaluator

## Purpose
Produce trustworthy evaluations with auditable criteria and calibrated uncertainty. A grading score is not truth unless it is grounded in a valid rubric and verified evaluation data.

## When to use
Use for exam answer grading, rubric-based assessment, model-output evaluation or domain-specific evaluator design. For creative/product-quality evaluation, create a fresh domain rubric; do not reuse exam-mark metrics blindly.

## Workflow
1. Identify question/task type, rubric/version, reference evidence, score range and adjudicator role.
2. Validate input identity, completeness and source hash. Keep OCR ground truth separate from teacher marks and model-generated transcript.
3. Select the simplest valid baseline: exact match, deterministic rule, symbolic math, structured feature model, RAG/LLM or hybrid.
4. Use deterministic/rubric/symbolic checks as authority where supported; model scoring is advisory outside that scope.
5. Require every criterion score to reference the answer span/evidence and rubric criterion.
6. Calibrate confidence on held-out adjudicated data; abstain on low confidence, missing evidence or rubric conflict.
7. Route uncertain/high-impact cases to human review; record reviewer disagreement and adjudication.
8. Freeze dataset hash/split, student/booklet or subject grouping, model version, rubric version, prompt/config and runtime.
9. Report per-question/per-class metrics and confidence intervals; separate LIVE, SIMULATED, INFERRED and PENDING results.
10. Retain failures and corrections as immutable evaluation cases.

## Verification
Test exact, paraphrase, partial credit, wrong method/right numeric result, OCR noise, missing page, rubric conflict, unsupported response, prompt injection, adversarial formatting, low confidence, calibration shift, subgroup error and human review. Avoid data leakage across student/booklet/time splits.

## Deliverables
Structured criterion scores, evidence spans, confidence/abstention, calibration, split/hash, evaluator/rubric/model version, human adjudication, error analysis and limitations.

## Future skill architecture phases
Create SkillManifest and SkillPacks by task family (OCR, deterministic grading, symbolic math, RAG/LLM judging, calibration/human review). Publish EvaluationRun only for actual measured runs; simulated/scripted benchmark artefacts remain explicitly labelled.
