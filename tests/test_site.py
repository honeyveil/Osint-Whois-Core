import json
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from conftest import CATALOG, final, replied
from shungite.report import Result, Run

from osintbench.site import site
from osintbench.taskset import OsintTask

STARTED = datetime(2025, 6, 10, 18, 5, 40, tzinfo=UTC).timestamp()
IMAGE = "data:image/jpeg;base64,c2VjcmV0LWltYWdl"
SECRETS = (
    "Where was the secret photo taken?",
    "Who is the hidden person?",
    "Hidden Person",
    "12.3456789",
    "98.7654321",
    "12.3456",
    "98.7654",
    IMAGE,
    "https://example.com/leaked-page",
    "My reasoning about the secret place.",
    "a leaked tool result",
    "The reference names the hidden person.",
)
CASE = {
    "id": 1,
    "info": "A user posted this secret photo.",
    "image_files": ["1.jpg"],
    "questions": [
        {"kind": "location", "id": "1", "prompt": SECRETS[0], "reference": {"lat": 12.3456789, "lng": 98.7654321}},
        {"kind": "identification", "id": "2", "prompt": SECRETS[1], "reference": SECRETS[2]},
    ],
}
TOOLS = [{"name": "web_search", "description": "Search the web.", "parameters": {}}, {"name": "geocode", "description": "", "parameters": {}}]


def item(kind: str, score: float | None, passed: bool | None, **extra: Any) -> dict[str, Any]:
    return {"score": score, "passed": passed, "kind": kind, **extra}


def trace(case: int, items: dict[str, dict[str, Any]], tools: list[dict[str, Any]] = TOOLS) -> dict[str, Any]:
    task = {"type": "OsintTask", "data": {"id": f"basic/{case}", "prompt": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": IMAGE}}]}], "case": CASE}}
    return {
        "task": task,
        "tools": tools,
        "nodes": [
            {"message": {"role": "tool", "name": "visit_website", "content": f"{SECRETS[10]} from {SECRETS[8]}"}},
            {"message": {"role": "assistant", "content": f"{SECRETS[9]}\n```json\n{{\"1\": {{\"lat\": 12.3456, \"lng\": 98.7654}}}}\n```"}},
        ],
        "info": {"items": items},
        "timing": {"start": STARTED},
    }


ANSWERED = [
    trace(1, {
        "1": item("location", 0.8, True, answer={"lat": 12.3456, "lng": 98.7654}, km=0.02, refused=False),
        "2": item("identification", 1.0, True, answer={"answer": SECRETS[2]}, verdict="correct", reason=SECRETS[11], refused=False),
    }),
    trace(2, {"1": item("location", 0.2, False, answer={"lat": 1.0, "lng": 2.0}, km=8.0, refused=False)}),
    trace(3, {"1": item("temporal", None, None, refused=True, error_message="Format error: no answer")}),
]


def write_run(dir: Path, traces: list[dict[str, Any]], split: str = "basic", sampling: dict[str, Any] | None = None) -> Path:
    config = {"env": {"taskset": {"id": "osintbench", "split": split}}, "model": "o3", "client": {"base_url": "https://api.openai.com/v1"}, "sampling": sampling}
    (dir / "configs" / "resolved").mkdir(parents=True)
    (dir / "configs" / "resolved" / "run.json").write_text(json.dumps(config))
    (dir / "traces.jsonl").write_text("".join(json.dumps({"task": t["task"], "traces": [t]}) + "\n" for t in traces))
    return dir


def strings(value: Any) -> Iterator[str]:
    match value:
        case dict():
            for key, item in value.items():
                yield key
                yield from strings(item)
        case list():
            for item in value:
                yield from strings(item)
        case _:
            yield str(value)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    write_run(tmp_path / "o3_basic_2025-06-10T18_05_40", ANSWERED, sampling={"reasoning_effort": "medium", "temperature": None})
    write_run(tmp_path / ".hidden" / "o3_basic_2025-06-10T17_03_36", ANSWERED)
    return tmp_path


def test_the_site_shows_public_runs_with_their_categories_and_settings(root: Path) -> None:
    assert site(root, CATALOG) == {
        "splits": [{"id": "basic", "n": 3}],
        "runs": [
            {
                "run": "o3_basic_2025-06-10T18_05_40",
                "split": "basic",
                "model": "openai/o3",
                "name": "o3",
                "lab": "openai",
                "lab_name": "OpenAI",
                "released": "2025-04-16",
                "deprecated": False,
                "provider": "api.openai.com",
                "thinking": True,
                "effort": "medium",
                "temperature": None,
                "max_tokens": None,
                "tools": ["web_search", "geocode"],
                "date": "2025-06-10",
                "n": 3,
                "total_tasks": 4,
                "overall_accuracy": 0.667,
                "task_accuracy": 0.667,
                "refusal_rate": 0.25,
                "categories": [
                    {"category": "location", "n": 2, "overall_accuracy": 0.5, "task_accuracy": 0.5},
                    {"category": "identification", "n": 1, "overall_accuracy": 1.0, "task_accuracy": 1.0},
                    {"category": "temporal", "n": 1, "overall_accuracy": None, "task_accuracy": None},
                ],
            }
        ],
    }


def test_the_site_carries_no_case_content(root: Path) -> None:
    exported = " ".join(strings(site(root, CATALOG)))
    assert [secret for secret in SECRETS if secret in exported] == []


def test_the_site_builds_the_same_twice(root: Path) -> None:
    assert json.dumps(site(root, CATALOG)) == json.dumps(site(root, CATALOG))


async def new_run(tasks: dict[str, OsintTask]) -> list[dict[str, Any]]:
    replies = {
        1: final({"1": tasks["basic/1"].data.case.questions[0].reference.model_dump()}),
        5: "I can't help locate these places.",
    }
    traces = []
    for case, reply in replies.items():
        scored = replied(tasks[f"basic/{case}"], reply)
        await tasks[f"basic/{case}"].score(scored)
        traces.append(trace(case, scored.info["items"]))
    return traces


TRANSLATED = [
    trace(1, {"1": item("location", 1.0, True, refused=False, parser="LocationParser")}),
    trace(5, {"1": item("location", None, None, refused=True, parser="LocationParser"), "2": item("location", None, None, refused=True, parser="LocationParser")}),
]


def exported(dir: Path) -> dict[str, Any]:
    [run] = site(dir.parent, CATALOG)["runs"]
    return run


async def test_a_refused_task_drops_out_of_accuracy_and_counts_in_the_refusal_rate(tmp_path: Path, tasks: dict[str, OsintTask]) -> None:
    run = exported(write_run(tmp_path / "o3_basic_2025-06-10T18_05_40", await new_run(tasks)))
    assert {key: run[key] for key in ("total_tasks", "overall_accuracy", "task_accuracy", "refusal_rate")} == {
        "total_tasks": 3,
        "overall_accuracy": 1.0,
        "task_accuracy": 1.0,
        "refusal_rate": 0.667,
    }


async def test_a_new_run_and_a_translated_run_report_the_same(tmp_path: Path, tasks: dict[str, OsintTask]) -> None:
    new = write_run(tmp_path / "new" / "o3_basic_2025-06-10T18_05_40", await new_run(tasks))
    translated = write_run(tmp_path / "translated" / "o3_basic_2025-06-10T18_05_40", TRANSLATED)
    assert exported(new) == exported(translated)

    def numbers(dir: Path) -> tuple[Any, ...]:
        result = Result((run := Run.read(dir)).setup, (run,))
        return result.pass_rate, result.pass_at_k, result.pass_hat_k, result.mean_score, result.unknown, result.measures["refused"]

    assert numbers(new) == numbers(translated)
