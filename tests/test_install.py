"""Every entry point must import with only the packages in requirements.txt."""

import importlib
import math

import pytest

from src.evaluator import _mean


@pytest.mark.parametrize(
    "module",
    ["src.pipeline", "src.evaluator", "src.self_improve", "api.app", "run_eval", "ragas.metrics"],
)
def test_entry_points_import(module):
    importlib.import_module(module)


def test_health_route_answers_without_api_keys():
    from api.app import create_app

    assert create_app().test_client().get("/health").status_code == 200


def test_ragas_scores_are_averaged_over_questions():
    assert _mean([1.0, 0.5, math.nan, None]) == 0.75
    assert _mean([math.nan]) == 0.0
