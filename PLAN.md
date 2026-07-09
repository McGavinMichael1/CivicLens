# CivicLens - Multimodal Triage & Dispatch for Municipal 311 Reports

> AI-powered triage system that ingests citizen 311 reports (photo + free text), verifies and classifies the issue with vision models, deduplicates against nearby open reports, retrieves the governing municipal service standard via RAG, and emits a routed, prioritized work order - with confidence-gated human review.

**Status:** Planning
**Timeline:** 12 weeks (solo)
**Author:** Michael

---

## 1. Problem & Goals

Municipal 311 intake is largely manual: reports are misrouted between departments, duplicates inflate queues, and severity is assessed inconsistently. CivicLens automates the triage step while keeping a human in the loop for low-confidence cases.

### Goals
1. **Routing accuracy >= 90%** against historical ground truth (NYC/Toronto 311 datasets provide labeled department + resolution data).
2. **Dedup precision >= 0.9** - never merge distinct issues; recall is secondary.
3. **Full traceability** - every work order links to the agent trace, retrieved policy chunks, and confidence scores that produced it.
4. **Cost-aware** - cheap classifier path for obvious cases; VLM reserved for ambiguous ones.

### Non-Goals (v1)
- Real-time city integration / Open311 write-back
- Fine-tuning custom vision models (zero-shot only)
- Multi-city configuration (design for it, ship one city)

---

## 2. Data Sources

| Source | Use | Notes |
|---|---|---|
| NYC 311 Open Data (Socrata API) | Ground-truth eval set, category taxonomy | Millions of records w/ department, status, resolution time |
| Toronto Open Data - 311 Service Requests | Second eval set, Canadian taxonomy | CSV dumps, refreshed regularly |
| Toronto service-level standards / bylaws (PDF/HTML) | RAG corpus for the Policy agent | Public documents defining SLAs per issue type |
| Self-captured photos (KW area) + synthetic pairings | Vision pipeline demo/test data | 311 datasets rarely include images; pair categories with representative photos |
| Mapillary / Street View imagery (optional) | Supplementary vision test cases | License check before redistribution |

---

## 3. Architecture Overview

```
                        +-------------------------------+
                        |        FastAPI Gateway         |
                        |  POST /reports  GET /orders    |
                        +---------------+-----------------+
                                        | enqueue
                        +---------------v-----------------+
                        |   Worker (ARQ / Celery)          |
                        |   runs LangGraph pipeline        |
                        +---------------+-----------------+
              +-------------------------+-------------------------+
              v                         v                         v
     +-----------------+      +-----------------+      +-----------------+
     |  Vision models  |      |  Postgres 16    |      |  LLM providers  |
     |  (vLLM / HF     |      |  + pgvector     |      |  (hosted API +  |
     |  endpoint)      |      |  reports, orders|      |  small local)   |
     +-----------------+      |  policy chunks  |      +-----------------+
                              +-----------------+
                                        |
                        +---------------v-----------------+
                        |  Review Queue UI (React)         |
                        |  low-confidence cases only       |
                        +-----------------------------------+
```

**Stack:** Python 3.12, FastAPI, LangGraph, PostgreSQL 16 + pgvector, sentence-transformers, ARQ workers, vLLM (or HF Inference Endpoint) for the VLM, Langfuse for tracing, Docker Compose for local dev, GitHub Actions for CI (tests + eval suite).

---

## 4. LangGraph State Machine

### 4.1 Graph Diagram

```mermaid
stateDiagram-v2
    [*] --> Intake
    Intake --> Rejected: image/text mismatch or spam
    Intake --> VisionAnalyst: has image
    Intake --> TextRouter: text-only report
    VisionAnalyst --> Dedup
    TextRouter --> Dedup
    Dedup --> MergeOrder: duplicate found (sim >= tau_dup)
    Dedup --> PolicyRAG: novel report
    PolicyRAG --> Dispatcher
    Dispatcher --> ConfidenceGate
    ConfidenceGate --> WorkOrder: all scores >= tau_auto
    ConfidenceGate --> HumanReview: any score < tau_auto
    HumanReview --> WorkOrder: approved/corrected
    HumanReview --> Rejected: reviewer rejects
    MergeOrder --> [*]
    WorkOrder --> [*]
    Rejected --> [*]
```

### 4.2 Shared State Schema

```python
from typing import Literal, Optional
from pydantic import BaseModel, Field

class Detection(BaseModel):
    label: str                      # e.g. "pothole"
    confidence: float
    bbox: tuple[float, float, float, float]

class VisionFindings(BaseModel):
    detections: list[Detection]
    vqa_answers: dict[str, str]     # question -> answer
    est_size_m: Optional[float]     # from depth estimation; None if low quality
    image_text_consistent: bool     # does photo support the text claim?

class PolicyContext(BaseModel):
    department: str
    sla_days: int
    citations: list[str]            # chunk ids from pgvector
    faithfulness_ok: bool           # post-hoc citation check passed

class TriageState(BaseModel):
    # --- input ---
    report_id: str
    text: str
    image_path: Optional[str]
    lat: float
    lon: float
    submitted_at: str

    # --- accumulated by nodes ---
    category: Optional[str] = None
    category_confidence: float = 0.0
    vision: Optional[VisionFindings] = None
    severity: Optional[Literal["low", "medium", "high", "critical"]] = None
    severity_confidence: float = 0.0
    duplicate_of: Optional[str] = None
    dup_similarity: float = 0.0
    policy: Optional[PolicyContext] = None

    # --- control flow ---
    route: Optional[str] = None
    needs_review: bool = False
    review_reasons: list[str] = Field(default_factory=list)
    rejected_reason: Optional[str] = None
    cost_usd: float = 0.0           # accumulated per-node inference cost
```

### 4.3 Node Responsibilities

| Node | Model(s) | Responsibility | Failure behavior |
|---|---|---|---|
| **Intake** | small hosted LLM + CLIP-style similarity | Validate text, PII scrub, check image-text consistency, spam filter | Mismatch -> `Rejected` with reason |
| **VisionAnalyst** | Grounding DINO (zero-shot detection), Qwen2.5-VL (VQA), Depth Anything (size est.) | Detect issue objects, answer severity questions ("blocking a lane?"), estimate physical size | Detection empty -> fall back to text-only path, flag for review |
| **TextRouter** | zero-shot classifier (BART-MNLI class) -> escalate to LLM if confidence < tau | Category from free text only | Low confidence -> `needs_review` |
| **Dedup** | sentence-transformers embedding + geo filter | pgvector cosine search over open reports within 150 m; combine `sim_text`, `sim_category`, `geo_dist` into dup score | Never auto-merge below tau_dup; borderline -> review |
| **PolicyRAG** | hybrid retrieval (BM25 + dense) + reranker + LLM | Retrieve service standard, determine department + SLA, cite chunks; post-hoc faithfulness check that cited chunks actually support the answer | Failed faithfulness -> `needs_review` |
| **Dispatcher** | LLM (structured output) | Assemble work order: summary, department, priority, SLA date, evidence links | Schema validation failure -> retry once, then review |
| **ConfidenceGate** | rules, no model | `needs_review = any(score < tau_auto) or vision.image_text_consistent == False` | - |

### 4.4 Design Rules

- **Every model output carries a confidence score;** thresholds (`tau_auto`, `tau_dup`) live in config, tuned against the eval set - never hardcoded in nodes.
- **Nodes are pure-ish:** read state, call tools, return a state delta. All I/O (DB writes, queue pushes) happens at graph edges via checkpointer + a final persistence step, so the graph replays cleanly in evals.
- **LangGraph checkpointing to Postgres** so any report's run can be resumed/inspected; the review UI reads checkpoints directly.
- **Cost accounting per node** accumulates into `state.cost_usd`; surfaced in Langfuse and in the eval report.

---

## 5. Eval Harness

The eval suite is a first-class package (`evals/`) wired into CI. Any PR touching prompts, models, thresholds, or graph structure runs it.

### 5.1 Datasets

| Dataset | Size | Source | Labels |
|---|---|---|---|
| `golden_routing.jsonl` | 500 | Stratified sample of NYC + Toronto historical reports | department, category, resolution_time |
| `golden_dedup.jsonl` | 200 pairs | Hand-labeled from clustered historical reports | duplicate: yes/no |
| `golden_vision.jsonl` | 100 | Self-captured + curated photos | issue present y/n, category, rough size class |
| `golden_rag.jsonl` | 150 Q/A | Written from policy docs | expected department + SLA + supporting passage |
| `adversarial.jsonl` | 50 | Mismatched image/text, spam, prompt-injection in report text, PII | expected: reject or review |

Datasets are versioned in-repo (small) with a `DATASET_CARD.md` documenting sampling method and label provenance.

### 5.2 Metrics

**Deterministic (code-scored):**
- Routing accuracy, per-department precision/recall + confusion matrix
- Dedup precision / recall / F1 at current tau_dup, plus PR curve to pick thresholds
- Severity calibration: Spearman correlation between predicted priority and actual historical resolution time
- Review-rate: % of reports gated to human review (target band 10-25% - too low means overconfident, too high means useless automation)
- Cost: mean and p95 $/report; latency p50/p95 per node
- Adversarial pass rate: % of adversarial cases correctly rejected/gated

**LLM-as-judge (rubric-scored, judge != pipeline model):**
- RAG faithfulness: does the cited chunk actually entail the SLA/department claim? (1-5 rubric, binary pass at >=4)
- Work-order quality: completeness, actionability, no hallucinated details (rubric)
- Judge reliability: 30-case human-labeled subset to measure judge-human agreement (Cohen's kappa) before trusting judge scores

### 5.3 Harness Design

```
evals/
+-- datasets/            # versioned jsonl + DATASET_CARD.md
+-- runners/
|   +-- run_graph.py     # replays golden cases through the LangGraph app
|   +-- run_component.py # unit-level: just dedup, just retrieval, etc.
+-- scorers/
|   +-- deterministic.py # accuracy, P/R, calibration, cost
|   +-- judge.py         # rubric prompts, judge model client, kappa check
+-- report.py            # markdown + JSON report, diff vs. baseline
+-- baselines/           # committed metric snapshots per release tag
```

- **Component evals before end-to-end:** retrieval hit-rate@k is measured independently of generation, dedup independently of routing - so a regression pinpoints the broken component.
- **Baseline diffing:** `report.py` compares current run to the committed baseline; CI fails if routing accuracy drops > 2 pts, dedup precision drops at all, or adversarial pass rate drops.
- **Determinism:** temperature 0, pinned model versions, seeded sampling; judge prompts versioned alongside code.
- **Experiment log:** every eval run appends to `experiments/LOG.md` (config hash, metrics, one-line takeaway). Negative results stay in the log - including the depth-estimation experiment if it gets cut.

### 5.4 CI Integration

```yaml
# .github/workflows/eval.yml (sketch)
on:
  pull_request:
    paths: ["app/**", "prompts/**", "evals/**", "config/**"]
jobs:
  eval:
    steps:
      - run: pytest tests/            # unit tests first, cheap
      - run: python -m evals.runners.run_component --suite retrieval,dedup
      - run: python -m evals.runners.run_graph --dataset golden_routing --sample 150
      - run: python -m evals.report --against baselines/latest.json --fail-on-regression
```

Full 500-case runs happen nightly / pre-release; PRs run a stratified 150-case sample to keep CI under ~10 min and costs bounded.

---

## 6. Milestones

### Weeks 1-4 - Ingestion + Vision + Routing
- [ ] Repo scaffolding, Docker Compose (Postgres+pgvector, Langfuse, worker)
- [ ] NYC/Toronto data ingestion + category taxonomy mapping
- [ ] Zero-shot detection + VQA pipeline; depth-estimation size experiment
- [ ] Text routing (zero-shot classifier -> LLM escalation)
- [ ] `golden_routing` + `golden_vision` datasets built; first baseline eval

### Weeks 5-8 - RAG, Dedup, Orchestration
- [ ] Policy doc ingestion, chunking, hybrid retrieval + reranker
- [ ] Dedup: embeddings + geo filter, threshold tuning on `golden_dedup`
- [ ] Full LangGraph graph with checkpointing + confidence gate
- [ ] Review-queue UI (React - delegated to Claude Code)
- [ ] `golden_rag` + `adversarial` datasets; component evals in CI

### Weeks 9-12 - LLMOps, Hardening, Write-up
- [ ] Langfuse tracing, per-node cost/latency dashboards
- [ ] Cost optimization: cheap-path classifier, prompt caching, model routing
- [ ] Full eval report with baseline history; judge kappa study
- [ ] Load test (target: 100 concurrent reports without queue collapse)
- [ ] Architecture write-up + eval-methodology blog post
- [ ] Demo video: photo submission -> trace -> work order

---

## 7. Risks & Mitigations

| Risk | Likelihood | Mitigation |
|---|---|---|
| Monocular depth too noisy for size estimates | High | Treat as experiment; ship without it, document negative result |
| 311 datasets lack images | Certain | Vision eval uses self-captured/curated photos; routing eval is text-only and still valid |
| Judge scores unreliable | Medium | kappa study vs. human labels before trusting; fall back to human spot-checks |
| VLM hosting cost | Medium | Quantized model on vLLM, batch inference, cheap-path routing |
| Scope creep on UI | Medium | Review queue is a table + approve/edit/reject. Nothing more in v1 |

---

## 8. Definition of Done (v1)

- End-to-end: photo+text in -> work order or review item out, fully traced
- Routing accuracy >= 90%, dedup precision >= 0.9 on golden sets
- Eval suite runs in CI with baseline regression gating
- One-command local setup (`docker compose up`) + seeded demo data
- README with architecture diagram, eval results table, and honest limitations section
