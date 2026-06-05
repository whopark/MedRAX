"""Oracle tests for SPEC-CONF-001 — per-tool confidence & abstention (AC-1..AC-9).

Stub-tool based: no GPU or model weights required. Reuses the SPEC-LEDGER-001
stub pattern (``_StubTool``, ``_FakeModel``, ``_call``, ``_state``, ``_cfg``,
``_completed``) and drives ``Agent.execute_tools`` directly. Maps 1:1 to
acceptance.md. Default ``confidence_threshold`` is 0.5.
"""

import ast

from langchain_core.messages import AIMessage
from langchain_core.tools import BaseTool

from medrax.agent.agent import Agent
from medrax.agent.ledger import format_confidence_caveats


class _StubTool(BaseTool):
    """Deterministic stand-in for a CXR tool. ``behavior`` is ('return', value)
    or ('raise', exception)."""

    name: str = "stub"
    description: str = "stub tool for tests"
    behavior: tuple = ("return", None)

    def _run(self, image_path: str = "", **kwargs):
        mode, payload = self.behavior
        if mode == "raise":
            raise payload
        return payload


class _FakeModel:
    """Stands in for the LLM; only ``bind_tools`` is used during Agent init."""

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):  # pragma: no cover - not exercised here
        raise NotImplementedError


def _tool(name, behavior):
    return _StubTool(name=name, description=f"{name} stub", behavior=behavior)


def _agent(tools, tmp_path, log_tools=True, confidence_threshold=0.5):
    return Agent(
        model=_FakeModel(),
        tools=tools,
        log_tools=log_tools,
        log_dir=str(tmp_path),
        confidence_threshold=confidence_threshold,
    )


def _call(tool_name, call_id, image_path="a.png"):
    return {"name": tool_name, "args": {"image_path": image_path}, "id": call_id, "type": "tool_call"}


def _state(calls):
    return {"messages": [AIMessage(content="", tool_calls=calls)]}


def _cfg(thread_id):
    return {"configurable": {"thread_id": thread_id}}


def _completed(payload):
    return ("return", (payload, {"analysis_status": "completed"}))


# --- AC-1: classifier confidence equals the max class probability -------------
def test_ac1_classifier_confidence_max_class_prob(tmp_path):
    agent = _agent(
        [_tool("chest_xray_classifier", _completed({"Pneumonia": 0.81}))], tmp_path
    )
    agent.execute_tools(_state([_call("chest_xray_classifier", "clf-1")]), _cfg("t-clf"))

    entry = agent.ledger.get("t-clf")[0]
    assert entry["confidence"] == 0.81
    assert entry["low_confidence"] is False


# --- AC-2: segmentation confidence equals max per-organ confidence_score ------
def test_ac2_segmentation_confidence_max_organ(tmp_path):
    payload = {
        "segmentation_image_path": "temp/seg.png",
        "metrics": {
            "Heart": {"confidence_score": 0.9},
            "Left Lung": {"confidence_score": 0.4},
        },
    }
    agent = _agent([_tool("chest_xray_segmentation", _completed(payload))], tmp_path)
    agent.execute_tools(_state([_call("chest_xray_segmentation", "seg-1")]), _cfg("t-seg"))

    entry = agent.ledger.get("t-seg")[0]
    assert entry["confidence"] == 0.9
    assert entry["low_confidence"] is False


# --- AC-3: free-text tool yields null confidence, never a fabricated number ----
def test_ac3_freetext_tool_null_confidence(tmp_path):
    payload = {"response": "There is a small left pleural effusion."}
    agent = _agent([_tool("chest_xray_expert", _completed(payload))], tmp_path)
    agent.execute_tools(_state([_call("chest_xray_expert", "vqa-1")]), _cfg("t-vqa"))

    entry = agent.ledger.get("t-vqa")[0]
    assert entry["confidence"] is None
    assert entry["low_confidence"] is False


# --- AC-4: threshold boundary, confidence just below the threshold is low ------
def test_ac4_below_threshold_is_low(tmp_path):
    agent = _agent(
        [_tool("chest_xray_classifier", _completed({"Nodule": 0.49}))],
        tmp_path,
        confidence_threshold=0.5,
    )
    agent.execute_tools(_state([_call("chest_xray_classifier", "low-x")]), _cfg("t-low"))

    entry = agent.ledger.get("t-low")[0]
    assert entry["confidence"] == 0.49
    assert entry["low_confidence"] is True


# --- AC-5: threshold boundary, confidence exactly at threshold is not low ------
def test_ac5_at_threshold_is_not_low(tmp_path):
    agent = _agent(
        [_tool("chest_xray_classifier", _completed({"Mass": 0.5}))],
        tmp_path,
        confidence_threshold=0.5,
    )
    agent.execute_tools(_state([_call("chest_xray_classifier", "eq-x")]), _cfg("t-eq"))

    entry = agent.ledger.get("t-eq")[0]
    assert entry["confidence"] == 0.5
    # strict less-than: 0.5 < 0.5 is False
    assert entry["low_confidence"] is False


# --- AC-6: caveat summary lists exactly the low-confidence findings -----------
def test_ac6_caveat_summary_membership(tmp_path):
    agent = _agent(
        [
            _tool("chest_xray_classifier", _completed({"Edema": 0.30})),
            _tool(
                "chest_xray_segmentation",
                _completed(
                    {
                        "segmentation_image_path": "temp/s.png",
                        "metrics": {"Heart": {"confidence_score": 0.95}},
                    }
                ),
            ),
            _tool("chest_xray_expert", _completed({"response": "Mild cardiomegaly."})),
        ],
        tmp_path,
        confidence_threshold=0.5,
    )
    calls = [
        _call("chest_xray_classifier", "low-1"),
        _call("chest_xray_segmentation", "high-1"),
        _call("chest_xray_expert", "text-1"),
    ]
    agent.execute_tools(_state(calls), _cfg("t-cav"))

    summary = agent.confidence_caveats("t-cav")
    assert len(summary) == 1
    assert summary[0]["tool_call_id"] == "low-1"
    assert summary[0]["tool_name"] == "chest_xray_classifier"
    ids = {item["tool_call_id"] for item in summary}
    assert "high-1" not in ids  # 0.95 is at/above threshold
    assert "text-1" not in ids  # confidence is None


# --- AC-7: ToolMessage.content stays byte-identical str(result) ---------------
def test_ac7_content_byte_identical(tmp_path):
    result_value = ({"Pneumonia": 0.81}, {"analysis_status": "completed"})
    agent = _agent([_tool("chest_xray_classifier", ("return", result_value))], tmp_path)
    out = agent.execute_tools(
        _state([_call("chest_xray_classifier", "bc-1")]), _cfg("t-bc")
    )

    msg = out["messages"][0]
    assert msg.content == str(result_value)
    assert ast.literal_eval(msg.content)[0] == {"Pneumonia": 0.81}


def test_ac7_content_byte_identical_low_confidence(tmp_path):
    # A low-confidence call must still leave content byte-identical.
    result_value = ({"Nodule": 0.49}, {"analysis_status": "completed"})
    agent = _agent(
        [_tool("chest_xray_classifier", ("return", result_value))],
        tmp_path,
        confidence_threshold=0.5,
    )
    out = agent.execute_tools(
        _state([_call("chest_xray_classifier", "bc-low")]), _cfg("t-bclow")
    )

    msg = out["messages"][0]
    assert msg.content == str(result_value)
    assert ast.literal_eval(msg.content)[0] == {"Nodule": 0.49}
    assert agent.ledger.get("t-bclow")[0]["low_confidence"] is True


# --- AC-8: cardinality preserved and topology unchanged -----------------------
def test_ac8_cardinality_and_topology(tmp_path):
    agent = _agent(
        [
            _tool("chest_xray_classifier", _completed({"Pneumonia": 0.81})),
            _tool("chest_xray_expert", _completed({"response": "ok"})),
        ],
        tmp_path,
    )
    calls = [
        _call("chest_xray_classifier", "c-1"),
        _call("chest_xray_expert", "c-2"),
        _call("chest_xray_classifier", "c-3"),
    ]
    agent.execute_tools(_state(calls), _cfg("t-card"))

    entries = {e["tool_call_id"]: e for e in agent.ledger.get("t-card")}
    assert set(entries) == {"c-1", "c-2", "c-3"}
    for entry in entries.values():
        assert "confidence" in entry
        assert "low_confidence" in entry
        assert isinstance(entry["low_confidence"], bool)
    assert entries["c-2"]["confidence"] is None
    assert entries["c-2"]["low_confidence"] is False

    graph = agent.workflow.get_graph()
    nodes = set(graph.nodes.keys())
    assert {"__start__", "process", "execute", "__end__"} <= nodes
    # no abstain / HITL node added
    assert not any("abstain" in n.lower() or "hitl" in n.lower() for n in nodes)
    edges = {(e.source, e.target) for e in graph.edges}
    assert ("__start__", "process") in edges
    assert ("process", "execute") in edges
    assert ("execute", "process") in edges
    assert ("process", "__end__") in edges


# --- AC-9: pure caveat formatter renders the low-confidence caveat ------------
def test_ac9_formatter_non_empty_for_low_confidence(tmp_path):
    agent = _agent(
        [
            _tool("chest_xray_classifier", _completed({"Edema": 0.30})),
            _tool(
                "chest_xray_segmentation",
                _completed(
                    {
                        "segmentation_image_path": "temp/s.png",
                        "metrics": {"Heart": {"confidence_score": 0.95}},
                    }
                ),
            ),
            _tool("chest_xray_expert", _completed({"response": "Mild cardiomegaly."})),
        ],
        tmp_path,
        confidence_threshold=0.5,
    )
    calls = [
        _call("chest_xray_classifier", "low-1"),
        _call("chest_xray_segmentation", "high-1"),
        _call("chest_xray_expert", "text-1"),
    ]
    agent.execute_tools(_state(calls), _cfg("t-cav9"))

    text = format_confidence_caveats(agent.confidence_caveats("t-cav9"))
    assert text  # non-empty
    assert "chest_xray_classifier" in text
    # the at/above-threshold and null entries are not named
    assert "chest_xray_segmentation" not in text
    assert "chest_xray_expert" not in text


def test_ac9_formatter_empty_when_no_low_confidence(tmp_path):
    assert format_confidence_caveats([]) == ""
