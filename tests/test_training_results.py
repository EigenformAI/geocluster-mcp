import json
from pathlib import Path

import pytest

from tools import training
from training import HypothesisEvaluator, SessionManager, StructuredHypothesis
from training.evaluator import parse_hypothesis_response


@pytest.fixture
def session(workspace, monkeypatch):
    monkeypatch.setenv("MCP_WORKSPACE_ROOT", str(workspace))
    manager = SessionManager()
    monkeypatch.setattr(training, "get_session_manager", lambda: manager)
    (workspace / "survey.csv").write_text("Au,Cu\n1,4\n3,4\n")
    session_id = training.start_training_session("What do the assays show?")["session_id"]
    training.record_tool_call("query_data", {"path": "survey.csv"}, {"count": 2})
    return session_id


def generate(monkeypatch, session, predictions, requested=None):
    number = len(predictions) if requested is None else requested

    def respond(system_prompt, user_prompt):
        return {"content": json.dumps(predictions)}

    monkeypatch.setattr(training, "_call_llm", respond)
    return training.generate_hypotheses(session, number)


def test_prompt_requests_consistent_count(session, monkeypatch):
    def respond(system_prompt, user_prompt):
        assert "exactly 2 " in user_prompt.lower()
        assert "exactly 2 " in system_prompt.lower()
        return {"content": "1. High\n2) Low"}

    monkeypatch.setattr(training, "_call_llm", respond)
    assert training.generate_hypotheses(session, 2)["hypotheses_count"] == 2


def test_save_preserves_grades_and_skips_manual_review(session, monkeypatch):
    prediction = {"claim_type": "distribution", "column_a": "Au", "is_correct": True,
                  "actual_value": 999, "specificity_score": 5}
    result = generate(monkeypatch, session, [
        {**prediction, "text": "Mean near 2", "value_range": [1, 3]},
        {"claim_type": "general", "text": "A qualitative claim", "is_correct": True},
        {**prediction, "text": "Mean near 5", "value_range": [4, 5]},
    ])
    assert all(h["is_correct"] is None and h["actual_value"] is None
               and h["specificity_score"] == 0 for h in result["hypotheses"])
    summary = training.evaluate_hypotheses(session, "survey.csv")["summary"]
    saved = training.end_training_session(session)
    assert saved["correct_count"] == saved["rejected_count"] == saved["unevaluated_count"] == 1
    assert saved["avg_specificity_correct"] == summary["avg_specificity_correct"] == 2
    assert saved["avg_specificity_rejected"] == summary["avg_specificity_incorrect"] == 3
    correct = json.loads(Path(saved["correct_path"]).read_text())
    rejected = json.loads(Path(saved["rejected_path"]).read_text())
    assert correct["correct"] is True and rejected["correct"] is False
    assert (correct["hypothesis_index"], rejected["hypothesis_index"]) == (0, 2)
    assert (correct["specificity_score"], rejected["specificity_score"]) == (2, 3)
    assert correct["actual_value"] == rejected["actual_value"] == "2.0"
    log = json.loads(Path(saved["session_path"]).read_text())
    assert log["finalized"] is True
    assert log["hypotheses_evaluated"] == log["evaluation_results"]["evaluated_hypotheses"]
    assert [h["is_correct"] for h in log["hypotheses_evaluated"]] == [True, None, False]


def test_failed_save_keeps_graded_session_open_for_retry(session, monkeypatch):
    generate(monkeypatch, session, [{"text": "Two rows", "claim_type": "count", "expected_count": 2}])
    training.evaluate_hypotheses(session)

    def unavailable(*args):
        raise OSError("Storage unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(training.TrainingDataStorage, "save_session", unavailable)
        with pytest.raises(OSError, match="Storage unavailable"):
            training.end_training_session(session)

    active = training.get_session_manager().get_session(session)
    assert not active.finalized
    saved = training.end_training_session(session)
    assert json.loads(Path(saved["correct_path"]).read_text())["completion"] == "Two rows"
    assert json.loads(Path(saved["session_path"]).read_text())["finalized"] is True
    assert training.get_session_manager().get_session(session) is None


def test_source_grades_are_serializable_and_exhaustive(session, monkeypatch):
    existence = {"claim_type": "existence", "column_a": "Au"}
    generate(monkeypatch, session, [
        {**existence, "text": "Above 2", "threshold": 2},
        {**existence, "text": "Above 3", "threshold": 3},
        {"text": "Positive", "claim_type": "correlation", "column_a": "Au",
         "column_b": "Cu", "direction": "positive"},
    ])
    grades = training.evaluate_hypotheses(session, "survey.csv")
    assert [h["actual_value"] for h in grades["correct"]] == [1]
    assert [h["actual_value"] for h in grades["incorrect"]] == [0]
    assert [h["actual_value"] for h in grades["unevaluated"]] == [None]
    json.dumps(grades, allow_nan=False)
    assert training.end_training_session(session)["status"] == "saved"


def test_failed_regeneration_preserves_grades_but_success_requires_regrading(session, monkeypatch):
    first = {"text": "Two rows", "claim_type": "count", "expected_count": 2}
    second = {**first, "text": "Three rows", "expected_count": 3}
    generate(monkeypatch, session, [first])
    assert training.evaluate_hypotheses(session)["summary"]["correct_count"] == 1
    assert "error" in generate(monkeypatch, session, [second, second], requested=1)
    active = training.get_session_manager().get_session(session)
    assert active.hypotheses[0]["text"] == "Two rows"
    assert active.evaluation_results["correct_count"] == 1
    assert generate(monkeypatch, session, [second])["status"] == "success"
    assert "error" in training.end_training_session(session)
    assert training.evaluate_hypotheses(session)["summary"]["incorrect_count"] == 1
    saved = training.end_training_session(session)
    assert Path(saved["correct_path"]).read_text() == ""
    assert json.loads(Path(saved["rejected_path"]).read_text())["completion"] == "Three rows"


def test_source_warning_only_when_requested_and_unavailable(session, monkeypatch):
    generate(monkeypatch, session, [
        {"text": "Two rows", "claim_type": "count", "expected_count": 2},
        {"text": "Low mean", "claim_type": "distribution", "column_a": "Au", "value_range": [1, 3]},
    ])
    assert "warning" not in training.evaluate_hypotheses(session)
    partial = training.evaluate_hypotheses(session, "missing.csv")
    assert "missing.csv" in partial["warning"]
    assert partial["summary"]["correct_count"] == partial["summary"]["unevaluated_count"] == 1
    log = json.loads(Path(training.end_training_session(session)["session_path"]).read_text())
    assert log["evaluation_results"]["warning"] == partial["warning"]


@pytest.mark.parametrize("bad", [
    {"claim_type": "unknown"}, {"magnitude_range": [1]}, {"value_range": [0, "2"]},
    {"count_range": [1.5, 3]}, {"value_range": [3, 1]}, {"threshold": []},
    {"expected_count": "1"}, {"reasoning": 3}, {"column_a": []}, {"direction": "up"},
    {"value_range": [1, float("inf")]}, {"claim_type": None},
])
def test_malformed_prediction_rejects_whole_response(session, monkeypatch, bad):
    result = generate(monkeypatch, session, [
        {"text": "One", "claim_type": "general"},
        {"text": "Two", "claim_type": "correlation", **bad},
    ])
    assert "error" in result
    assert "error" in training.evaluate_hypotheses(session)


def test_malformed_extra_prediction_cannot_replace_graded_set(session, monkeypatch):
    generate(monkeypatch, session, [{"text": "Two rows", "claim_type": "count", "expected_count": 2}])
    training.evaluate_hypotheses(session)
    result = generate(monkeypatch, session, [
        {"text": "One", "claim_type": "general"},
        {"text": "Two", "claim_type": "correlation", "magnitude_range": [1]},
    ], requested=1)
    assert "error" in result
    saved = training.end_training_session(session)
    assert json.loads(Path(saved["correct_path"]).read_text())["completion"] == "Two rows"


def test_numbered_fallback_remains_available():
    result = parse_hypothesis_response("1. High\n2) Within [1, 2]")
    assert [h.text for h in result] == ["High", "Within [1, 2]"]


@pytest.mark.parametrize(("tolerance", "correct"), [(0.1, False), (0.2, True)])
def test_anomaly_uses_configured_tolerance(tolerance, correct):
    prediction = StructuredHypothesis.from_dict({
        "text": "100 anomalies", "claim_type": "anomaly", "expected_count": 100,
    })
    result = HypothesisEvaluator(tolerance).evaluate(prediction, {"anomaly_count": 115})
    assert result.is_correct is correct
