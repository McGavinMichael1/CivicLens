# CivicLens

Multimodal triage and dispatch system for municipal 311 reports. Ingests citizen reports (photo + free text), verifies and classifies the issue with vision models, deduplicates against nearby open reports, retrieves the governing service standard via RAG, and emits a routed, prioritized work order - with confidence-gated human review.

> **Status:** planning. See [311_PLAN.md](311_PLAN.md) for the full design doc - architecture, LangGraph state machine, eval harness, and milestones.

## Problem

Municipal 311 intake is largely manual: reports are misrouted between departments, duplicates inflate queues, and severity is assessed inconsistently. CivicLens automates the triage step while keeping a human in the loop for low-confidence cases.

## Goals

- **Routing accuracy >= 90%** against historical ground truth (NYC/Toronto 311 datasets).
- **Dedup precision >= 0.9** - never merge distinct issues; recall is secondary.
- **Full traceability** - every work order links to the agent trace, retrieved policy chunks, and confidence scores that produced it.
- **Cost-aware** - cheap classifier path for obvious cases; VLM reserved for ambiguous ones.

See [311_PLAN.md](311_PLAN.md#1-problem--goals) for non-goals and full scope.

## Tech stack

Python 3.12 - FastAPI - LangGraph - PostgreSQL 16/pgvector - sentence-transformers - ARQ workers - vLLM/HF Inference (VLM) - Langfuse - Docker Compose - GitHub Actions.

See [311_PLAN.md](311_PLAN.md#3-architecture-overview) for the architecture diagram and rationale.

## Getting started

Not yet implemented - project is in the planning phase. Milestones are tracked in [311_PLAN.md](311_PLAN.md#6-milestones).
