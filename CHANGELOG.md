# Changelog

All notable changes to MedRAX are documented here.

## [Unreleased]

### Added
- **Findings ledger sidecar** (`medrax/agent/ledger.py`, SPEC-LEDGER-001): every tool
  call now produces a structured provenance envelope (`tool_name`, `tool_call_id`,
  `args`, `raw_output`, `provenance_source`, `timestamp`, optional `confidence`,
  `error`) attached additively to its `ToolMessage` via the `artifact` channel
  (falls back to `additional_kwargs["finding_envelope"]`). Envelopes are persisted to
  an external `FindingsLedger` keyed by `thread_id` and written to `logs/ledger.json`.
  `ToolMessage.content` is unchanged (`str(result)`), so existing string consumers are
  unaffected. Tool exceptions are now captured into a synthesized error tuple instead
  of aborting the run. Added `tests/test_ledger.py` (9 oracle tests). Proposed
  upstream in [bowang-lab/MedRAX#51](https://github.com/bowang-lab/MedRAX/pull/51).
- **Per-tool confidence & abstention (annotate-only)** (SPEC-CONF-001): each tool result
  now derives a best-effort `confidence` via a `CONFIDENCE_EXTRACTORS` registry (classifier
  max class probability, segmentation max per-organ `confidence_score`; free-text tools yield
  `null` — never a fabricated value), plus a `low_confidence` flag (`confidence < threshold`,
  default 0.5; `null` is "unknown", not low). `Agent.confidence_caveats(thread_id)` returns a
  deterministic summary of low-confidence findings, and the Gradio interface renders it next to
  the answer. No graph or `ToolMessage.content` change. Added `tests/test_confidence.py`
  (11 oracle tests).

### Changed
- `Agent.execute_tools` accepts the LangGraph `config` (typed `RunnableConfig`) to read
  `thread_id` for ledger keying; `_save_tool_calls` also appends ledger entries. No
  change to the `process ↔ execute` graph topology.
- `build_envelope` now **always** includes `confidence` (float or `null`) and a
  `low_confidence` boolean (was: `confidence` included only when non-null). Additive for
  JSON ledger consumers; `Agent` gained a `confidence_threshold` (default 0.5) constructor arg.
