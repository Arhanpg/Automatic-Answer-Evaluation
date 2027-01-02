# Evaluator methodology adoption — 2 January 2027

## Source inspected

[NVIDIA/SkillEvaluator](https://github.com/NVIDIA/SkillEvaluator), Apache-2.0, supplied as `SkillEvaluator-main.zip` (1,594 files). The transferable lesson is staged validation: cheaper static/harness checks precede optional semantic or task-impact evaluation, and incomplete/failed evidence must not be reported as a pass.

## Domain adaptation

This repository grades examination responses, not agent skills. Therefore:
- Do not adopt the SkillEvaluator codebase or its skill-quality score as the student-answer grading algorithm.
- Apply staged evaluator-engine validation: rubric/schema checks, OCR/input integrity checks, controlled paired grading against a human-adjudicated reference set, then uncertainty/calibration and release gates.
- Freeze question/rubric/preprocessing/model versions and retain raw grader outputs and human corrections.
- Keep simulated OCR/model comparisons clearly separated from measured inference and human-scored outcomes.
- Treat a severe grading error as a release blocker even when overall average metrics appear strong.

The existing `data-ai.llm-evaluation` and `evidence-grounded-evaluator` skills remain the relevant canonical procedures. No new runtime, agent-skill-evaluator dependency or benchmark dataset was installed by this documentation update.
