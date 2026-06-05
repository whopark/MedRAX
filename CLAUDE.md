# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

**MedRAX** — a medical reasoning agent for chest X-ray (CXR) interpretation. Built on LangChain / LangGraph, it wraps GPT-4o (or any OpenAI-compatible LLM) with a registry of specialized CXR analysis tools (classification, segmentation, grounding, VQA, report generation, image synthesis, DICOM processing) and exposes the whole thing through a Gradio chat UI.

Paper: arXiv:2502.02673 (ICML 2025). Benchmark: ChestAgentBench on Hugging Face (`wanglab/chest-agent-bench`).

## Common commands

```bash
# Install (editable, Python >= 3.10)
pip install -e .

# Launch the Gradio interface (port 8585, share=True by default)
python main.py

# Run the benchmark evaluation against ChestAgentBench
export OPENAI_API_KEY="..."
python quickstart.py \
    --model chatgpt-4o-latest \
    --temperature 0.2 \
    --max-cases 2 \
    --log-prefix chatgpt-4o-latest \
    --use-urls

# Formatters / linters (dev extras — pip install -e ".[dev]")
black .          # line-length 100, py310 target
isort .          # black profile, line-length 100
mypy medrax      # strict_optional = true, ignore_missing_imports = true
```

`pyproject.toml` declares `testpaths = ["tests"]` but no `tests/` directory exists yet — there is no unit test suite to run. The `experiments/` directory holds ad-hoc benchmark / comparison scripts (`benchmark_gpt4o.py`, `benchmark_chexagent.py`, etc.), not pytest tests.

## Environment

`.env` (loaded via `python-dotenv` in both `main.py` and `agent.py`):

- `OPENAI_API_KEY` — required.
- `OPENAI_BASE_URL` — optional; set for OpenAI-compatible providers (Ollama, LM Studio, DashScope/Qwen3-VL). When set, `main.py` forwards it to `ChatOpenAI` via `openai_kwargs`.
- `OPENAI_MODEL` — optional; convention only, not read by `main.py` (you still pass the model string to `initialize_agent` in code).

GPU is strongly recommended (`device="cuda"`). LLaVA-Med and the Maira-2 grounding tool support 8-bit / 4-bit quantization via `load_in_8bit=True`.

## Architecture

### Agent loop (`medrax/agent/agent.py`)

`Agent` is a thin wrapper around a LangGraph `StateGraph` with two nodes:

```
process  ──(has tool_calls)──>  execute  ──>  process
   │                                              │
   └──(no tool_calls)────────> END  <─────────────┘
```

- `process_request` prepends `SystemMessage(system_prompt)` and calls `model.invoke(messages)`.
- `execute_tools` runs each tool call from the last assistant message and emits `ToolMessage`s back into state.
- State is `{messages: Annotated[List[AnyMessage], operator.add]}` — new messages are appended, not replaced.
- A `MemorySaver` checkpointer (set up in `main.py`) keeps per-thread conversation state.
- When `log_tools=True`, every batch of tool results is dumped to `logs/tool_calls_<timestamp>.json`.
- **Findings ledger (`medrax/agent/ledger.py`, SPEC-LEDGER-001)**: each tool result also gets a structured provenance envelope (`tool_name`, `tool_call_id`, `args`, `raw_output`, `provenance_source`, `timestamp`, optional `confidence`, `error`) attached additively to the `ToolMessage` via its `artifact` field (falls back to `additional_kwargs["finding_envelope"]` if the installed langchain lacks `artifact`). `ToolMessage.content` is left as the byte-identical `str(result)`, so `interface.py`'s `eval(message.content)[0]` is unaffected. Envelopes are also persisted to a `FindingsLedger` keyed by `thread_id` (threaded in via the LangGraph `config`, no graph-edge change) and written to `logs/ledger.json` — same `log_dir` and retention as the per-batch logs (it stores the same `raw_output` the logs already hold; DICOM de-identification and rotation are separate, out-of-scope features). `provenance_source` is the upstream model identity (e.g. `chest_xray_classifier` → `DenseNet-121`) via `TOOL_SOURCE_MODEL`, distinct from the tool name. The `log_tools=False` guard skips both the log file and the ledger write.
- **Per-tool confidence & abstention (`medrax/agent/ledger.py`, SPEC-CONF-001)**: confidence is derived per tool via `derive_confidence(tool_name, result)` — a `CONFIDENCE_EXTRACTORS` registry (parallel to `TOOL_SOURCE_MODEL`) routes `chest_xray_classifier` → max class probability and `chest_xray_segmentation` → max per-organ `confidence_score`; unregistered tools fall back to the generic `extract_confidence` heuristic, then `None`. Confidence is **best-effort and uncalibrated**; `null` means "unavailable" (NOT low) — it is never fabricated for free-text tools (VQA, report-gen, grounding). The envelope now ALWAYS carries `confidence` (float or `null`) and a `low_confidence` boolean, where `low_confidence = confidence is not None and confidence < threshold` (strict `<`, so a value exactly at the threshold is not low). The threshold is `Agent(confidence_threshold=0.5)` (configurable). `Agent.confidence_caveats(thread_id)` / `FindingsLedger.confidence_caveats(thread_id)` return exactly the low-confidence entries (in call order); the pure `format_confidence_caveats(entries)` renders them as a string that `interface.py` appends next to the answer — additively, with no change to the graph or the byte-identical `ToolMessage.content`.

### Tool registry pattern (`main.py`)

`initialize_agent` builds an `all_tools` dict mapping tool names to **lambdas** (not instances). Only the names in `tools_to_use` are actually called — so commenting a name out of `selected_tools` prevents that tool's model weights from being downloaded or loaded into VRAM. This matters: `LlavaMedTool`, `XRayPhraseGroundingTool`, and `ChestXRayGeneratorTool` are the heavy ones and are commented out by default.

Each tool lives in its own file under `medrax/tools/` and subclasses `langchain_core.tools.BaseTool`, exposing a Pydantic input schema and a `_run` method. The tool list is re-exported via star imports in `medrax/tools/__init__.py`.

Tools that auto-download weights take a `cache_dir` (passed `model_dir` from `main.py`); `ChestXRayGeneratorTool` requires manual placement of RoentGen weights at `{model_dir}/roentgen` and is optional.

### Interface (`interface.py`)

`ChatInterface` (Gradio) keeps two file paths per upload:
- `original_file_path` — what the LLM/tools see (may be `.dcm`).
- `display_file_path` — what the UI shows (DICOM is converted via `DicomProcessorTool` before display).

Uploads land in `temp/`. Each new conversation gets a fresh `thread_id` for the checkpointer.

### Prompts (`medrax/docs/system_prompts.txt`)

Simple bracket-delimited format parsed by `medrax/utils/utils.py::load_prompts_from_file`:

```
[MEDICAL_ASSISTANT]
...prompt body...

[GENERAL_ASSISTANT]
...prompt body...
```

`main.py` selects `MEDICAL_ASSISTANT` by default.

### Embedded LLaVA-Med (`medrax/llava/`)

The LLaVA-Med model code is vendored into the repo (`model/`, `serve/`, `eval/`, `mm_utils.py`, …) rather than installed as a package. This is why `pyproject.toml` pins `transformers` to a specific GitHub commit — that commit's API is what the vendored LLaVA-Med code expects. **Do not bump `transformers` casually**; it will break LLaVA-Med.

### Benchmarking

- `quickstart.py` — drives ChestAgentBench against an OpenAI-compatible endpoint (raw multimodal request, no agent loop). Uses `tenacity` for retry with exponential backoff.
- `benchmark/create_benchmark.py` — utilities for constructing ChestAgentBench from Eurorad cases.
- `experiments/` — per-model evaluation scripts and log-analysis tools (`compare_runs.py`, `inspect_logs.py`, `validate_logs.py`).

## Dependency quirks

- `numpy<2` — pinned because several CXR model deps (notably `torchxrayvision` stack) are not yet numpy-2 compatible. Recent commit `dae30e2` enforces this.
- `transformers @ git+https://github.com/huggingface/transformers.git@88d9609...` — pinned commit for LLaVA-Med compatibility (see above).
- `gdcm`, `pylibjpeg` — needed for DICOM decoding via `pydicom`.
