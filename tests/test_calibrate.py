import json
from pathlib import Path

import pytest
from shungite.testing import FakeJudge

from osintbench.calibrate import Calibration, Sample, calibrate
from osintbench.judge import Ruling, TextJudge, TextJudgeConfig


def ruling(verdict: str) -> Ruling:
    return Ruling(verdict=verdict, reason="")


def sample(label: str, answer: str = "x") -> Sample:
    return Sample(case="basic/3", task="4", answer=answer, human_label=label)


def test_report_math() -> None:
    report = Calibration(
        samples=(sample("correct"), sample("incorrect"), sample("correct"), sample("incorrect")),
        runs=(
            (ruling("correct"), ruling("correct")),
            (ruling("incorrect"), ruling("correct")),
            (ruling("unknown"), ruling("unknown")),
            (ruling("incorrect"), ruling("incorrect")),
        ),
    )
    assert report.agreement == 5 / 8
    assert report.flip_rate == 1 / 4
    assert report.unknown_rate == 2 / 8
    assert len(report.disagreements) == 2
    assert "agreement with human labels: 62.5%" in str(report)


async def test_calibration_runs_the_judge_k_times_per_sample(dataset: Path) -> None:
    replies = iter(["VERDICT: CORRECT", "VERDICT: CORRECT", "VERDICT: CORRECT", "VERDICT: INCORRECT"])
    judge = FakeJudge(lambda prompt: next(replies))
    samples = (sample("correct", "Harrowmere Bypass"), Sample(case="basic/3", task="2", answer="Nobody", human_label="incorrect"))
    async with judge.serving() as base_url:
        config = TextJudgeConfig(model="fake-judge", base_url=base_url, api_key_var="OSINTBENCH_FAKE_KEY")
        report = await calibrate(TextJudge(config), dataset, samples, k=2)
    assert len(judge.requests) == 4
    assert sum("<answer>\nNobody\n</answer>" in prompt for prompt in judge.prompts) == 2
    assert len(report.runs) == 2 and all(len(rulings) == 2 for rulings in report.runs)
    assert report.flip_rate in (0.0, 0.5)


async def test_calibration_refuses_code_graded_tasks(dataset: Path) -> None:
    config = TextJudgeConfig(model="m", base_url="http://127.0.0.1:9/v1", api_key_var="K")
    with pytest.raises(ValueError, match="basic/3 task 3 is not a judge-graded task"):
        await calibrate(TextJudge(config), dataset, (Sample(case="basic/3", task="3", answer="2013", human_label="correct"),), k=2)


def test_samples_parse_from_jsonl() -> None:
    line = json.dumps({"case": "basic/27", "task": "1", "answer": "Voss", "human_label": "correct"})
    assert Sample.model_validate_json(line) == Sample(case="basic/27", task="1", answer="Voss", human_label="correct")
