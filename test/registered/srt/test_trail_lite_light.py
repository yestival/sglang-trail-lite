from __future__ import annotations

import ast
import os
import textwrap
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

ROOT = Path(__file__).resolve().parents[3]

SCHEDULE_POLICY_PATH = ROOT / "python/sglang/srt/managers/schedule_policy.py"
TRAIL_PREDICTOR_PATH = ROOT / "python/sglang/srt/managers/trail_predictor.py"
SCHEDULER_PATH = ROOT / "python/sglang/srt/managers/scheduler.py"
SCHEDULE_BATCH_PATH = ROOT / "python/sglang/srt/managers/schedule_batch.py"
SERVER_ARGS_PATH = ROOT / "python/sglang/srt/server_args.py"


def make_req(
    *,
    pred=None,
    max_new_tokens=64,
    output_len=0,
    priority=0,
    queue_ts=0.0,
    prompt_tokens=16,
    prompt_text="hello world",
):
    return SimpleNamespace(
        predicted_remaining_steps=pred,
        sampling_params=SimpleNamespace(max_new_tokens=max_new_tokens),
        output_ids=list(range(output_len)),
        priority=priority,
        time_stats=SimpleNamespace(wait_queue_entry_time=queue_ts),
        origin_input_ids=list(range(prompt_tokens)),
        origin_input_text=prompt_text,
    )


def _load_staticmethod_from_class(file_path: Path, class_name: str, method_name: str):
    src = file_path.read_text()
    mod = ast.parse(src)

    for node in mod.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == method_name:
                    func_src = textwrap.dedent(ast.get_source_segment(src, item))
                    ns = {}
                    exec("from __future__ import annotations\n" + func_src, ns)
                    obj = ns[method_name]
                    if isinstance(obj, staticmethod):
                        return obj.__func__
                    return obj

    raise RuntimeError(f"Cannot find {class_name}.{method_name} in {file_path}")


def _load_class(file_path: Path, class_name: str):
    src = file_path.read_text()
    mod = ast.parse(src)

    for node in mod.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            cls_src = textwrap.dedent(ast.get_source_segment(src, node))
            ns = {
                "os": os,
                "Optional": Optional,
                "Req": object,
            }
            exec("from __future__ import annotations\n" + cls_src, ns)
            return ns[class_name]

    raise RuntimeError(f"Cannot find class {class_name} in {file_path}")


def test_source_wiring_exists():
    assert '"trail-lite"' in SERVER_ARGS_PATH.read_text()
    assert "predicted_remaining_steps" in SCHEDULE_BATCH_PATH.read_text()
    assert "TrailPredictor" in SCHEDULER_PATH.read_text()
    assert "_apply_trail_predictions" in SCHEDULER_PATH.read_text()


def test_trail_lite_sort_uses_predicted_remaining_steps():
    sort_fn = _load_staticmethod_from_class(
        SCHEDULE_POLICY_PATH,
        "SchedulePolicy",
        "_sort_by_predicted_remaining_output",
    )

    waiting = [
        make_req(pred=30, queue_ts=3.0),
        make_req(pred=10, queue_ts=1.0),
        make_req(pred=20, queue_ts=2.0),
    ]

    sort_fn(
        waiting,
        enable_priority_scheduling=False,
        priority_sign=1,
    )

    assert [req.predicted_remaining_steps for req in waiting] == [10, 20, 30]


def test_trail_lite_sort_falls_back_to_budget_when_prediction_missing():
    sort_fn = _load_staticmethod_from_class(
        SCHEDULE_POLICY_PATH,
        "SchedulePolicy",
        "_sort_by_predicted_remaining_output",
    )

    waiting = [
        make_req(pred=None, max_new_tokens=50, output_len=40, queue_ts=2.0),
        make_req(pred=20, max_new_tokens=100, output_len=0, queue_ts=1.0),
    ]

    sort_fn(
        waiting,
        enable_priority_scheduling=False,
        priority_sign=1,
    )

    first = waiting[0]
    second = waiting[1]

    first_remaining = (
        first.predicted_remaining_steps
        if first.predicted_remaining_steps is not None
        else first.sampling_params.max_new_tokens - len(first.output_ids)
    )
    second_remaining = (
        second.predicted_remaining_steps
        if second.predicted_remaining_steps is not None
        else second.sampling_params.max_new_tokens - len(second.output_ids)
    )

    assert first_remaining == 10
    assert second_remaining == 20


def test_trail_lite_priority_order_is_respected():
    sort_fn = _load_staticmethod_from_class(
        SCHEDULE_POLICY_PATH,
        "SchedulePolicy",
        "_sort_by_predicted_remaining_output",
    )

    high_priority = make_req(pred=50, priority=10, queue_ts=2.0)
    low_priority = make_req(pred=1, priority=0, queue_ts=1.0)
    waiting = [low_priority, high_priority]

    sort_fn(
        waiting,
        enable_priority_scheduling=True,
        priority_sign=-1,
    )

    assert waiting[0].priority == 10
    assert waiting[1].priority == 0


def test_trail_predictor_respects_remaining_budget():
    TrailPredictor = _load_class(TRAIL_PREDICTOR_PATH, "TrailPredictor")
    predictor = TrailPredictor(base_tokens=128)

    req = make_req(
        pred=None,
        max_new_tokens=64,
        output_len=60,
        prompt_tokens=200,
        prompt_text="x" * 4000,
    )

    pred = predictor.predict_remaining_steps(req)
    assert pred == 4


def test_trail_predictor_returns_zero_when_budget_is_zero():
    TrailPredictor = _load_class(TRAIL_PREDICTOR_PATH, "TrailPredictor")
    predictor = TrailPredictor()

    req = make_req(
        pred=None,
        max_new_tokens=32,
        output_len=32,
        prompt_tokens=20,
        prompt_text="done",
    )

    pred = predictor.predict_remaining_steps(req)
    assert pred == 0


def test_trail_predictor_annotate_sets_initial_prediction_once():
    TrailPredictor = _load_class(TRAIL_PREDICTOR_PATH, "TrailPredictor")
    predictor = TrailPredictor(base_tokens=128)

    req = make_req(
        pred=None,
        max_new_tokens=64,
        output_len=0,
        prompt_tokens=200,
        prompt_text="x" * 4000,
    )

    first = predictor.annotate_req(req)

    assert req.predicted_remaining_steps == first
    assert req.initial_predicted_remaining_steps == first

    req.output_ids = list(range(10))
    second = predictor.annotate_req(req)

    assert req.predicted_remaining_steps == second
    assert req.initial_predicted_remaining_steps == first
