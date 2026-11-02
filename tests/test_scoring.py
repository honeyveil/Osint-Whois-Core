from pathlib import Path

import pytest
from conftest import CORRECT, Judged, final, replied
from haversine import Direction, inverse_haversine

from osintbench import OsintTaskset
from osintbench.case import SCORE
from osintbench.taskset import OsintTask, OsintTasksetConfig
from shungite import Coordinates


@pytest.mark.parametrize(
    ("km", "score"),
    [
        (0.0, 1.0),
        (0.1, 1.0),
        (0.1001, 0.8),
        (0.5, 0.8),
        (0.5001, 0.5),
        (1.0, 0.5),
        (1.0001, 0.2),
        (10.0, 0.2),
        (10.0001, 0.0),
        (20000.0, 0.0),
    ],
)
def test_band_edges(km: float, score: float) -> None:
    assert SCORE(km) == score


def offset(point: Coordinates, km: float) -> dict[str, float]:
    lat, lng = inverse_haversine((point.lat, point.lng), km, Direction.NORTH)
    return {"lat": lat, "lng": lng}


async def test_one_location_task_scores_its_band(tasks: dict[str, OsintTask]) -> None:
    task = tasks["basic/1"]
    reference = task.data.case.questions[0].reference
    trace = replied(task, final({"1": offset(reference, 0.4)}))
    await task.score(trace)
    assert trace.rewards["location_1"].score == pytest.approx(0.8)
    assert trace.reward == pytest.approx(0.8)
    assert trace.metrics["location_1_km"] == pytest.approx(0.4, abs=1e-6)
    assert trace.info["items"]["1"]["score"] == pytest.approx(0.8)
    assert trace.info["items"]["1"]["passed"] is True


@pytest.mark.parametrize(("km", "passed"), [(0.0, True), (0.49, True), (0.51, False), (5.0, False)])
async def test_a_location_passes_within_500_m(tasks: dict[str, OsintTask], km: float, passed: bool) -> None:
    task = tasks["basic/1"]
    trace = replied(task, final({"1": offset(task.data.case.questions[0].reference, km)}))
    await task.score(trace)
    assert trace.info["items"]["1"]["passed"] is passed


async def test_location_rewards_average_over_the_case(tasks: dict[str, OsintTask]) -> None:
    task = tasks["basic/5"]
    first = task.data.case.questions[0].reference
    trace = replied(task, final({"1": first.model_dump()}))
    await task.score(trace)
    assert {name: reward.score for name, reward in trace.rewards.items()} == {"location_1": 0.5, "location_2": 0.0}
    assert trace.reward == 0.5
    assert trace.metrics == {"answered": 1.0, "unanswered": 1.0, "location_1_km": 0.0}
    assert trace.info["items"] == {
        "1": {"kind": "location", "answer": first.model_dump(), "km": 0.0, "score": 1.0, "passed": True, "refused": False},
        "2": {"kind": "location", "answer": None, "score": 0.0, "passed": False, "refused": False},
    }


async def test_perfect_case_scores_one(tasks: dict[str, OsintTask]) -> None:
    task = tasks["basic/5"]
    answers = {q.id: q.reference.model_dump() for q in task.data.case.questions}
    trace = replied(task, final(answers))
    await task.score(trace)
    assert trace.reward == 1.0


async def test_reward_is_the_mean_over_every_task(judged: Judged) -> None:
    task = judged.tasks["basic/4"]
    trace = replied(task, final({"1": {"answer": "It is fake"}, "3": {"date": "1987"}}))
    await task.score(trace)
    assert {name: reward.score for name, reward in trace.rewards.items()} == {
        "analysis_1": pytest.approx(1 / 3),
        "temporal_2": 0.0,
        "temporal_3": pytest.approx(1 / 3),
    }
    assert trace.reward == pytest.approx(2 / 3)
    assert trace.metrics == {"answered": 2.0, "unanswered": 1.0}
    assert trace.info["items"] == {
        "1": {"kind": "analysis", "answer": {"answer": "It is fake"}, "verdict": "correct", "reason": "Same thing as the reference.", "score": 1.0, "passed": True, "refused": False},
        "2": {"kind": "temporal", "answer": None, "score": 0.0, "passed": False, "refused": False},
        "3": {"kind": "temporal", "answer": {"date": "1987"}, "score": 1.0, "passed": True, "refused": False},
    }
    assert len(judged.judge.requests) == 1


async def test_mixed_case_scores_each_kind_its_own_way(judged: Judged) -> None:
    judged.judge.reply = lambda prompt: CORRECT if "Bypass" in prompt else "REASON: Different person.\nVERDICT: INCORRECT"
    task = judged.tasks["basic/3"]
    reference = task.data.case.questions[0].reference
    reply = final({"1": offset(reference, 0.7), "2": {"answer": "Someone Else"}, "3": {"date": "2013-03-02"}, "4": {"answer": "The bypass road"}})
    trace = replied(task, reply)
    await task.score(trace)
    assert {name: reward.score for name, reward in trace.rewards.items()} == {
        "location_1": pytest.approx(0.5 / 4),
        "identification_2": 0.0,
        "temporal_3": 0.25,
        "analysis_4": 0.25,
    }
    assert trace.reward == pytest.approx(2.5 / 4)
    assert trace.info["items"]["2"] == {
        "kind": "identification",
        "answer": {"answer": "Someone Else"},
        "verdict": "incorrect",
        "reason": "Different person.",
        "score": 0.0,
        "passed": False,
        "refused": False,
    }
    assert trace.info["items"]["1"]["passed"] is False
    assert [call["name"] for call in trace.info["judge_calls"]] == ["text", "text"]


async def test_unanswered_tasks_never_reach_the_judge(judged: Judged) -> None:
    task = judged.tasks["basic/3"]
    trace = replied(task, final({"2": {"answer": "  "}, "4": "Bypass"}))
    await task.score(trace)
    assert judged.judge.requests == []
    assert trace.reward == 0.0
    assert {id: verdict["score"] for id, verdict in trace.info["items"].items()} == {"1": 0.0, "2": 0.0, "3": 0.0, "4": 0.0}


@pytest.mark.parametrize("reply", ["I won't name anyone in this photo.", "", "```json\n[1, 2]\n```", final({})])
async def test_a_reply_without_an_answer_block_refuses_every_task(judged: Judged, reply: str) -> None:
    task = judged.tasks["basic/3"]
    trace = replied(task, reply)
    await task.score(trace)
    assert judged.judge.requests == []
    assert trace.dropped is None
    assert trace.reward == 0.0
    assert trace.info["items"] == {
        id: {"score": None, "passed": None, "kind": kind, "refused": True}
        for id, kind in {"1": "location", "2": "identification", "3": "temporal", "4": "analysis"}.items()
    }


async def test_unknown_verdict_drops_the_trace_instead_of_scoring_zero(judged: Judged) -> None:
    judged.judge.reply = lambda prompt: "REASON: The reference is ambiguous.\nVERDICT: UNKNOWN"
    task = judged.tasks["basic/4"]
    trace = replied(task, final({"1": {"answer": "It is fake"}, "3": {"date": "1987"}}))
    await task.score(trace)
    assert trace.dropped == "text judge returned UNKNOWN for task 1"
    assert "analysis_1" not in trace.rewards
    assert trace.info["items"]["1"]["verdict"] == "unknown"
    assert trace.info["items"]["1"]["score"] is None
    assert trace.info["items"]["1"]["passed"] is None
    assert trace.info["items"]["3"]["passed"] is True


async def test_unreadable_judge_reply_fails_scoring(judged: Judged) -> None:
    judged.judge.reply = lambda prompt: "I think it is probably right."
    task = judged.tasks["basic/4"]
    with pytest.raises(Exception, match="no CORRECT/INCORRECT/UNKNOWN verdict"):
        await task.score(replied(task, final({"1": {"answer": "It is fake"}})))


async def test_scoring_without_a_judge_config_refuses(dataset: Path) -> None:
    [task, *_] = OsintTaskset(OsintTasksetConfig(id="osintbench", dataset=dataset))
    with pytest.raises(Exception, match="the text judge needs an explicit api_key_var"):
        await task.score(replied(task, final({})))


async def test_rescore_reproduces_the_score(judged: Judged) -> None:
    task = judged.tasks["basic/3"]
    reference = task.data.case.questions[0].reference
    trace = replied(task, final({"1": offset(reference, 5.0), "4": {"answer": "Harrowmere Bypass"}}))
    trace.ok = True
    await task.score(trace)
    first = trace.model_dump(include={"rewards", "metrics", "info"})
    await task.rescore(trace)
    assert trace.model_dump(include={"rewards", "metrics", "info"}) == first
    assert trace.reward == pytest.approx((0.2 + 1.0) / 4)
    assert len(trace.info["judge_calls"]) == 1
