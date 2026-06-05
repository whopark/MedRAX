"""Findings ledger sidecar for MedRAX (SPEC-LEDGER-001).

Gives every tool call structured, auditable provenance without touching the
``process <-> execute`` graph. Two pieces:

* ``build_envelope`` — a JSON-safe envelope (tool, inputs, raw output, source,
  timestamp, optional confidence) attached additively to each ``ToolMessage``.
* ``FindingsLedger`` — an external store keyed by ``thread_id``, file-backed
  under the agent's log directory (retention parity with the existing logs).

The envelope is supplementary metadata; ``ToolMessage.content`` is left untouched
so existing string consumers (e.g. ``interface.py`` ``eval(message.content)[0]``)
keep working.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

# Orchestration tool name -> upstream evidence-source / model identity (REQ-1).
# This is the model that actually produced the finding, kept distinct from the
# tool name so ``provenance_source`` is meaningful rather than a restatement.
TOOL_SOURCE_MODEL: Dict[str, str] = {
    "chest_xray_classifier": "DenseNet-121",
    "chest_xray_segmentation": "MedSAM",
    "chest_xray_grounding": "Maira-2",
    "chest_xray_report_generator": "SwinV2-CheXpert",
    "chest_xray_vqa": "CheXagent",
    "llava_med": "LLaVA-Med",
    "image_generator": "RoentGen",
}


def resolve_provenance_source(tool_name: str) -> str:
    """Resolve the upstream evidence-source identity for a tool (REQ-1).

    Falls back to ``tool:{tool_name}`` when no distinct upstream model is mapped.
    """
    return TOOL_SOURCE_MODEL.get(tool_name, f"tool:{tool_name}")


def _to_json_safe(value: Any) -> Tuple[Any, bool]:
    """Return ``(json_safe_value, had_unserializable)``.

    Tuples are normalized to lists and containers recurse. A value json cannot
    encode is string-coerced and ``had_unserializable`` is set True. Tuple->list
    normalization alone does NOT set the flag — only genuine coercion does.
    """
    if isinstance(value, (list, tuple)):
        flagged = False
        out: List[Any] = []
        for item in value:
            safe, item_flag = _to_json_safe(item)
            out.append(safe)
            flagged = flagged or item_flag
        return out, flagged
    if isinstance(value, dict):
        flagged = False
        out_map: Dict[str, Any] = {}
        for key, item in value.items():
            safe, item_flag = _to_json_safe(item)
            out_map[str(key)] = safe
            flagged = flagged or item_flag
        return out_map, flagged
    if value is None or isinstance(value, (str, int, float, bool)):
        return value, False
    return str(value), True


def extract_confidence(raw_output: Any) -> Optional[float]:
    """Best-effort confidence proxy (REQ-5).

    If the tool output is a ``(payload, metadata)`` pair (or a bare dict) whose
    payload is a dict of numeric scores in ``[0, 1]``, return the max. Returns
    ``None`` when no such signal exists — calibration is intentionally out of
    scope (the field is then omitted from the envelope).
    """
    payload = raw_output
    if isinstance(raw_output, (list, tuple)) and raw_output:
        payload = raw_output[0]
    if isinstance(payload, dict) and payload:
        values = list(payload.values())
        if all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v <= 1
            for v in values
        ):
            return max(values)
    return None


def _segmentation_confidence(result: Any) -> Optional[float]:
    """Max per-organ ``confidence_score`` for ``chest_xray_segmentation`` (SPEC-CONF-001 REQ-1).

    The payload is element ``[0]`` of the ``(payload, metadata)`` pair (or a bare
    dict). It carries ``payload["metrics"] = {organ: {... "confidence_score": float}}``.
    Returns the max ``confidence_score`` across organs, or ``None`` when no usable
    numeric score is present (never fabricated).
    """
    payload = result
    if isinstance(result, (list, tuple)) and result:
        payload = result[0]
    if not isinstance(payload, dict):
        return None
    metrics = payload.get("metrics")
    if not isinstance(metrics, dict) or not metrics:
        return None
    scores: List[float] = []
    for organ in metrics.values():
        if isinstance(organ, dict):
            score = organ.get("confidence_score")
            if isinstance(score, (int, float)) and not isinstance(score, bool):
                scores.append(float(score))
    return max(scores) if scores else None


# Per-tool confidence extractors keyed by tool name (SPEC-CONF-001 REQ-1),
# parallel to ``TOOL_SOURCE_MODEL``. Each callable takes the raw tool ``result``
# (the ``(payload, metadata)`` pair, payload at ``result[0]``) and returns a
# float or ``None``. Tools absent from this registry fall back to the generic
# ``extract_confidence`` heuristic, then to ``None`` — never a fabricated value.
CONFIDENCE_EXTRACTORS: Dict[str, Callable[[Any], Optional[float]]] = {
    "chest_xray_classifier": extract_confidence,
    "chest_xray_segmentation": _segmentation_confidence,
}


def derive_confidence(tool_name: str, result: Any) -> Optional[float]:
    """Dispatch confidence derivation on ``tool_name`` (SPEC-CONF-001 REQ-1, REQ-2).

    Routes to the registered per-tool extractor when one exists, else falls back
    to the generic ``extract_confidence`` heuristic, else ``None``. Free-text /
    no-signal tools (``chest_xray_expert``, ``chest_xray_report_generator``,
    ``xray_phrase_grounding``) have no registered extractor and carry no usable
    numeric signal, so they resolve to ``None`` (honest "unavailable", never a
    guessed number).
    """
    extractor = CONFIDENCE_EXTRACTORS.get(tool_name)
    if extractor is not None:
        return extractor(result)
    return extract_confidence(result)


def build_envelope(
    tool_name: str,
    tool_call_id: str,
    args: Any,
    raw_output: Any,
    *,
    raised: bool = False,
    confidence: Optional[float] = None,
    threshold: float = 0.5,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Build the JSON-safe provenance envelope for one tool call (REQ-1, REQ-8b).

    ``error`` is True when the tool raised (``raised``) or returned a value that
    had to be string-coerced.

    SPEC-CONF-001: ``confidence`` is ALWAYS included (the float value or ``None``)
    — a backward-compatible additive change for JSON consumers (the key may now be
    null). ``low_confidence`` is ``True`` iff ``confidence is not None and
    confidence < threshold`` (strict ``<``); a ``None`` confidence yields
    ``low_confidence = False`` ("unknown", not "low").
    """
    safe_args, _ = _to_json_safe(args)
    safe_output, had_unserializable = _to_json_safe(raw_output)
    low_confidence = confidence is not None and confidence < threshold
    envelope: Dict[str, Any] = {
        "tool_name": tool_name,
        "tool_call_id": tool_call_id,
        "args": safe_args,
        "raw_output": safe_output,
        "provenance_source": resolve_provenance_source(tool_name),
        "timestamp": (now or datetime.now()).isoformat(),
        "error": bool(raised or had_unserializable),
        "confidence": confidence,
        "low_confidence": low_confidence,
    }
    return envelope


def format_confidence_caveats(entries: List[Dict[str, Any]]) -> str:
    """Render the low-confidence caveat as a deterministic string (SPEC-CONF-001 REQ-5).

    Pure function of the caveat entries produced by
    ``FindingsLedger.confidence_caveats`` — no LLM call, no message-stream edit.
    Returns an empty string when there are no low-confidence entries (no-op).
    """
    if not entries:
        return ""
    items = []
    for entry in entries:
        conf = entry.get("confidence")
        conf_text = "unknown" if conf is None else f"{conf:.2f}"
        items.append(f"{entry.get('tool_name')} (confidence {conf_text})")
    joined = ", ".join(items)
    return (
        "Low-confidence caveat: the following finding(s) fell below the "
        f"confidence threshold and should be interpreted with caution: {joined}."
    )


class FindingsLedger:
    """External, ``thread_id``-keyed store of finding envelopes (REQ-3, REQ-10).

    File-backed under the agent's log directory for retention parity with the
    existing per-batch tool-call logs. No separate rotation/retention surface is
    introduced by this feature.
    """

    def __init__(self, log_dir: str = "logs", filename: str = "ledger.json") -> None:
        self.path = Path(log_dir) / filename
        self._index: Dict[str, List[Dict[str, Any]]] = {}

    def append(self, thread_id: Optional[str], entry: Dict[str, Any]) -> None:
        key = thread_id or "unknown"
        self._index.setdefault(key, []).append(entry)
        self._flush()

    def get(self, thread_id: Optional[str]) -> List[Dict[str, Any]]:
        return list(self._index.get(thread_id or "unknown", []))

    def confidence_caveats(self, thread_id: Optional[str]) -> List[Dict[str, Any]]:
        """Deterministic low-confidence caveat summary for a thread (SPEC-CONF-001 REQ-5).

        Returns exactly the entries whose ``low_confidence`` is ``True``, in
        original call order, each as ``{tool_call_id, tool_name, confidence}``.
        Entries with ``None`` confidence and entries at/above the threshold are
        excluded. Pure read of recorded ledger entries — no LLM call, no edit to
        ``ToolMessage.content``.
        """
        caveats: List[Dict[str, Any]] = []
        for entry in self.get(thread_id):
            if entry.get("low_confidence") is True:
                caveats.append(
                    {
                        "tool_call_id": entry.get("tool_call_id"),
                        "tool_name": entry.get("tool_name"),
                        "confidence": entry.get("confidence"),
                    }
                )
        return caveats

    def _flush(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as handle:
            json.dump(self._index, handle, indent=2)
