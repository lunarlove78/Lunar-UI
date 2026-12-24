"""Validate the axis-weight script option without an app, worker or user config."""
import pytest
from pydantic import ValidationError

from lunar.engine import xyz
from lunar.server.api import XyzBody


def test_axis_weight_survives_script_request_serialisation():
    body = XyzBody.model_validate({
        "request": {"prompt": "cat <lora:one:0.8>", "seed": 1},
        "x": {"type": "lora", "values": "one"},
        "options": {"lora_axis_weight": 0},
    })
    options = body.options.model_dump()
    assert options["lora_axis_weight"] == 0
    plan = xyz.build_plan(body.mode, body.request, body.x.model_dump(), options=options)
    assert "<lora:one:0>" in plan.apply(plan.cells[0])["prompt"]


def test_old_script_requests_keep_the_prompt_weight():
    body = XyzBody.model_validate({
        "request": {"prompt": "cat <lora:one:0.8>", "seed": 1},
        "x": {"type": "lora", "values": "one"},
    })
    plan = xyz.build_plan(body.mode, body.request, body.x.model_dump(), options=body.options.model_dump())
    assert "<lora:one:0.8>" in plan.apply(plan.cells[0])["prompt"]


@pytest.mark.parametrize("weight", [-6, 6, float("inf"), float("nan")])
def test_request_rejects_out_of_range_and_non_finite_axis_weights(weight):
    with pytest.raises(ValidationError):
        XyzBody.model_validate({"options": {"lora_axis_weight": weight}})
