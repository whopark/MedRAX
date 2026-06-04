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

### Changed
- `Agent.execute_tools` accepts the LangGraph `config` (typed `RunnableConfig`) to read
  `thread_id` for ledger keying; `_save_tool_calls` also appends ledger entries. No
  change to the `process ↔ execute` graph topology.
