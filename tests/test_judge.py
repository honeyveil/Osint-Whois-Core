import tomllib
from pathlib import Path

import pytest
from conftest import Judged, final, replied
from shungite.testing import FakeJudge

from osintbench.judge import Ruling, TextJudge, TextJudgeConfig, rendered


async def judged_prompt(judged: Judged, case: str, answers: dict[str, object]) -> str:
    task = judged.tasks[case]
    await task.score(replied(task, final(answers)))
    [prompt] = judged.judge.prompts
    return prompt


async def test_judge_sees_the_task_reference_and_only_the_extracted_answer(judged: Judged) -> None:
    task = judged.tasks["basic/3"]
    reply = "I looked hard. Maybe Harrowmere Ring?\n\n" + final({"4": {"answer": "Harrowmere Bypass"}})
    await task.score(replied(task, reply))
    [prompt] = judged.judge.prompts
    assert "Task:\nWhat road?\n" in prompt
    assert "- road: Harrowmere Bypass\n" in prompt
    assert "<answer>\nHarrowmere Bypass\n</answer>" in prompt
    assert "I looked hard" not in prompt
    assert "Ring" not in prompt
    assert "every part" in prompt and "hedges" in prompt


async def test_labelled_reference_parts_are_all_required(judged: Judged) -> None:
    prompt = await judged_prompt(judged, "basic/2", {"1": {"answer": "Hidden Person"}})
    assert "The answer must satisfy every part:\n- name: Hidden Person" in prompt


def test_reference_rendering() -> None:
    assert rendered("Lakemoor") == "Lakemoor"
    assert rendered({"leader": "Voss", "countries": ["Kingdom of Elbonia", "Elbonia"]}) == (
        "The answer must satisfy every part:\n- leader: Voss\n- countries: any one of: Kingdom of Elbonia; Elbonia"
    )


def test_base_config_pins_a_deterministic_judge() -> None:
    raw = tomllib.loads((Path(__file__).parents[1] / "configs" / "base.toml").read_text())
    judge = TextJudgeConfig.model_validate(raw["env"]["taskset"]["task"]["judge"])
    assert judge.sampling.temperature == 0


async def test_judge_request_uses_its_own_endpoint_and_temperature() -> None:
    judge = FakeJudge(lambda prompt: "REASON: ok.\nVERDICT: CORRECT")
    async with judge.serving() as base_url:
        config = TextJudgeConfig(model="fake-judge", base_url=base_url, api_key_var="OSINTBENCH_FAKE_KEY", sampling={"temperature": 0})
        ruling = await TextJudge(config).rule("Who?", "X", "X")
    assert ruling == Ruling(verdict="correct", reason="ok.")
    [request] = judge.requests
    assert request["model"] == "fake-judge"
    assert request["temperature"] == 0.0


@pytest.mark.parametrize(
    ("text", "verdict", "reason"),
    [
        ("REASON: Same city.\nVERDICT: CORRECT", "correct", "Same city."),
        ("REASON: Wrong ship.\nVERDICT: INCORRECT", "incorrect", "Wrong ship."),
        ("REASON: Reference is vague.\nVERDICT: UNKNOWN", "unknown", "Reference is vague."),
        ("**REASON:** Fine.\n**VERDICT:** correct", "correct", "Fine."),
        ("<think>VERDICT: INCORRECT</think>\nREASON: On reflection it matches.\nVERDICT: CORRECT", "correct", "On reflection it matches."),
        ("VERDICT: INCORRECT", "incorrect", ""),
    ],
)
def test_verdict_parsing(text: str, verdict: str, reason: str) -> None:
    assert Ruling.parse(text) == Ruling(verdict=verdict, reason=reason)


@pytest.mark.parametrize(
    "text",
    ["", "Correct.", "REASON: fine.\nVERDICT: <CORRECT, INCORRECT or UNKNOWN>", "VERDICT: PARTIAL", "The verdict is correct"],
)
def test_garbage_verdicts_raise(text: str) -> None:
    with pytest.raises(ValueError, match="no CORRECT/INCORRECT/UNKNOWN verdict"):
        Ruling.parse(text)


def test_scores_by_verdict() -> None:
    assert [Ruling(verdict=v, reason="").score for v in ("correct", "incorrect", "unknown")] == [1.0, 0.0, None]


@pytest.mark.parametrize("missing", ["model", "base_url", "api_key_var"])
def test_judge_endpoint_must_be_explicit(missing: str) -> None:
    fields = {"model": "m", "base_url": "http://judge/v1", "api_key_var": "JUDGE_KEY"}
    del fields[missing]
    with pytest.raises(ValueError, match=f"explicit {missing}"):
        TextJudgeConfig(**fields)
