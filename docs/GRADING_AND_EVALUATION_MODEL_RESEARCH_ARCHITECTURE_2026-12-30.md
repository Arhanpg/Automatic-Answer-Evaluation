# Automatic-Answer-Evaluation: rubric-aware grading and model-evaluation architecture

**Status:** architecture research extension. Treat the current README's benchmark evidence labels as authoritative: some benchmark values are simulated/scripted, and some engines have limited live coverage. Do not present those figures as independently reproduced GPU/model performance.

## 1. What this repo contributes

The working application combines exam parsing, OCR, red-ink separation, answer preprocessing, rubric-aware grading, symbolic mathematics, RAG, ML/LLM model comparison, uncertainty calibration and human review. Its strongest reusable design idea for the wider agent ecosystem is **evaluation discipline**: distinct task rubrics, model comparison, evidence provenance, calibration and explicit human-review queues.

This does not mean the handwritten-exam models are suitable for creative writing or video quality. Reuse evaluation patterns and typed components only after a domain-specific test demonstrates fit.

## 2. Five grading architectures

| Candidate | Design | Strength | Limitation |
|---|---|---|---|
| G1 exact deterministic key | String/regex and exact numeric answer | Cheap and high precision for narrow exact answers | Fails paraphrase, derivation and partial credit |
| G2 rubric/rule engine | Question-specific rubric, semantic criteria, symbolic math and weighted partial credit | Explainable and auditable | Rubric authoring burden and edge cases |
| G3 classical ML regression/classification | Handcrafted/OCR/answer features with Ridge/GBDT/CatBoost etc. | Efficient and interpretable feature importance | Needs representative labels; OCR noise and small sample risk |
| G4 embedding/RAG + LLM judge | Retrieve rubric exemplars/reference evidence then score structured criteria | Handles semantic equivalence and open responses | Model bias, retrieval errors and unsupported reasoning |
| G5 evidence-grounded hybrid ensemble | Preprocessing + deterministic/rubric/symbolic checks + selective RAG/LLM + calibrated fusion + human review | Uses appropriate method by question type and uncertainty | More components and calibration complexity |

**Provisional direction:** G5 with deterministic/rubric/symbolic baseline as authority for supported question classes. The model/ensemble is advisory where uncertainty or open-text judgment is high.

## 3. Evaluation truth labels and data splits

Every response needs the actual question, answer, rubric version, reference answer, examiner marks, human adjudication and evidence locator. Split at student/booklet level as current README describes; keep all answers for one student in one partition. For generalization claims, also test time/course/instructor shift. Do not randomly split pages or answer variants from the same script across train/test.

For OCR, use human-transcribed ground truth. Teacher-mark extraction and student handwriting recognition have separate labels; do not evaluate them with one text metric. Keep simulated results distinct from real inference outputs.

## 4. Five evaluation and adjudication options

1. Deterministic test assertions and exact matching.
2. Rubric-derived criterion scores and symbolic verification.
3. Classical model predictions with calibration.
4. Single LLM-as-judge with cited rubric evidence and strict output schema.
5. Calibrated multi-stage evaluator: deterministic checks, question-type router, optional independent judges, confidence/abstain threshold, expert review queue and adjudicated ground truth.

Prefer option 5 for open-ended cases, but do not assume multi-model voting is accurate; model errors can be correlated. LLM judgments must cite the criterion and answer span, and cannot invent a mark outside rubric constraints.

## 5. Confidence and abstention

Output predicted score, interval/confidence class, rubric criteria met/not met, supporting answer spans, contradiction/omission, model versions and reason for abstention. Calibrate on validation data (e.g. reliability diagram, Brier/ECE) and evaluate class/score error. High-stakes or low-confidence items route to a human rather than auto-grade.

## 6. Metrics

- OCR: CER/WER, page/region coverage, red-ink separation precision/recall.
- Grading: MAE/RMSE, within-one-mark, quadratic weighted kappa, rank/correlation, per-question and score-band error.
- Calibration: Brier, ECE, coverage vs risk, selective accuracy.
- Robustness: handwriting quality, language/script, math notation, page layout and rubric-version shift.
- Operations: throughput, latency, CPU/GPU memory, failure rate, reviewer time and accepted-grade cost.

Report sample size and confidence intervals. Aggregate QWK/MAE can hide a weak question or subgroup; keep per-item diagnostics.

## 7. Reusable components for creative evaluation

The creative pipeline can reuse the methodology:
- rubric version and criterion-level evidence;
- blind pairwise candidate comparison;
- human adjudication and reviewer agreement;
- confidence/abstention;
- frozen data splits and data provenance;
- evaluation reports with live/simulated status.

But write fresh rubrics for story, hook, character voice, promise fulfilment, visual identity, voice emotion and audience comprehension. Exam-mark accuracy metrics do not transfer to entertainment quality.

## 8. Evidence and integration discipline

Each benchmark row says LIVE, SIMULATED, CALIBRATED, INFERRED or PENDING. Preserve exact scripts/commands, environment, dataset manifest hash and raw result files. Do not advertise a model as GPU-accelerated if device telemetry shows CPU. BharatASR can learn from the same ground-truth discipline; VidTrace can supply timestamped artifacts only with appropriate audio rights.

## 9. Promotion gate

No model wins based on leaderboard tables alone. Require independent data, correct student-level split, live execution on the target setup, reproducible outputs, per-question metrics, calibration, failure analysis and human review. Current simulated comparison artifacts remain useful hypotheses, not production performance guarantees.
