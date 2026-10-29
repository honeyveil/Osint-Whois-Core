import asyncio
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import verifiers.v1 as vf
from conftest import CASES, CORRECT, final, write_split
from shungite.testing import FakeJudge, FakeModel, Reply, ToolCall
from haversine import Direction, inverse_haversine
from verifiers.v1.utils.trace_store import read_episodes

from osintbench import OsintTaskset
from osintbench.taskset import CaseData, OsintTasksetConfig

ROOT = Path(__file__).parents[1]
TOOL_CACHE = Path(__file__).parent / "fixtures" / "tool-cache"
TOOLS = {
    "web_search",
    "visit_website",
    "geocode",
    "overpass_query",
    "get_exif",
    "reverse_image_search",
    "view_reverse_image_result",
    "street_view",
}
needs_tmp = pytest.mark.skipif(not os.access("/tmp", os.W_OK), reason="verifiers writes /tmp/vf-port-*")


async def vf_run(model: FakeModel, dataset: Path, out: Path, *options: str, judge: FakeJudge | None = None) -> FakeJudge:
    judge = judge or FakeJudge(lambda prompt: CORRECT)
    async with model.serving() as base_url, judge.serving() as judge_url:
        process = await asyncio.create_subprocess_exec(
            str(Path(sys.executable).parent / "vf-run"),
            "@", "configs/base.toml",
            "-m", "fake-model",
            "--client.base-url", base_url,
            "--client.api-key-var", "OSINTBENCH_FAKE_KEY",
            "--env.taskset.task.judge.model", "fake-judge",
            "--env.taskset.task.judge.base-url", judge_url,
            "--env.taskset.task.judge.api-key-var", "OSINTBENCH_FAKE_KEY",
            "--env.taskset.dataset", str(dataset),
            "-n", "1",
            "-o", str(out),
            "--run.dir", "e2e",
            *options,
            cwd=ROOT,
            env=os.environ | {"OSINTBENCH_FAKE_KEY": "fake"},
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        output, _ = await asyncio.wait_for(process.communicate(), timeout=600)
    assert process.returncode == 0, output.decode()
    return judge


def only_trace(out: Path) -> vf.Trace[CaseData]:
    [episode] = read_episodes(out / "e2e", vf.Trace[CaseData])
    [trace] = episode.traces
    return trace


@needs_tmp
async def test_vf_run_scores_a_case_through_the_fake_model(tmp_path: Path) -> None:
    dataset = write_split(tmp_path / "dataset", CASES[:1], {"1.jpg": (64, 64)})
    task = next(iter(OsintTaskset(OsintTasksetConfig(id="osintbench", dataset=dataset))))
    case = task.data.case
    model = FakeModel(
        [
            ToolCall("get_exif", {"image": case.image_files[0]}),
            Reply(final({q.id: q.reference.model_dump() for q in case.questions})),
        ]
    )
    await vf_run(model, dataset, tmp_path / "out")

    first, second = model.requests
    assert {tool["function"]["name"] for tool in first["tools"]} == TOOLS
    [user] = [m for m in first["messages"] if m["role"] == "user"]
    assert any(part["type"] == "image_url" and part["image_url"]["url"].startswith("data:image/jpeg;base64,") for part in user["content"])
    [tool_result] = [m for m in second["messages"] if m["role"] == "tool"]
    assert tool_result["name"] == "get_exif"
    assert not str(tool_result["content"]).startswith("error")

    trace = only_trace(tmp_path / "out")
    assert trace.ok
    assert trace.reward == 1.0
    assert all(verdict["score"] == 1.0 for verdict in trace.info["items"].values())


@needs_tmp
async def test_vf_run_replays_a_street_view_image_to_the_model(tmp_path: Path) -> None:
    point = {"lat": 48.8584, "lng": 2.2945}
    case = {
        "id": 1,
        "info": "A user posted this photo.",
        "images": ["images/1.jpg"],
        "tasks": [{"id": 1, "type": "location", "prompt": "Where is this?", "answer": point}],
    }
    dataset = write_split(tmp_path / "dataset", [case], {"1.jpg": (64, 64)})
    shutil.copytree(TOOL_CACHE, dataset / "basic" / "tool-cache")
    model = FakeModel([ToolCall("street_view", point), Reply(final({"1": point}))])
    await vf_run(model, dataset, tmp_path / "out", "--env.taskset.cache", "replay")

    _, second = model.requests
    [tool_result] = [m for m in second["messages"] if m["role"] == "tool"]
    assert tool_result["name"] == "street_view"
    text, image = tool_result["content"]
    assert text["text"].startswith("Panorama Xta4ugN_QRTIo3XDFLujgw at 48.858440, 2.294514")
    assert image["type"] == "image_url"
    assert image["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert only_trace(tmp_path / "out").reward == 1.0


@needs_tmp
async def test_vf_run_grades_a_mixed_case_by_code_and_judge(tmp_path: Path) -> None:
    point = {"lat": 48.8584, "lng": 2.2945}
    case = {
        "id": 1,
        "info": "A mixed case.",
        "tasks": [
            {"id": 1, "type": "location", "prompt": "Where?", "answer": point},
            {"id": 2, "type": "temporal", "prompt": "What date?", "answer": {"date": "2013-03-01 or 2013-03-02"}},
            {"id": 3, "type": "temporal", "prompt": "What month?", "answer": {"date": "2020-05"}},
            {"id": 4, "type": "analysis", "prompt": "What road?", "answer": "Harrowmere Bypass"},
            {"id": 5, "type": "identification", "prompt": "Who?", "answer": {"leader": "Voss", "report": "Harbor ledger"}},
            {"id": 6, "type": "identification", "prompt": "Which ship?", "answer": "MV Gullwing"},
        ],
    }
    dataset = write_split(tmp_path / "dataset", [case], {})
    answers = {
        "1": point,
        "2": {"date": "2013-03-02"},
        "3": {"date": "2020"},
        "4": {"answer": "Harrowmere bypass road"},
        "5": {"answer": "Voss"},
    }
    judge = FakeJudge(lambda prompt: CORRECT if "Harrowmere" in prompt else "REASON: Misses the report.\nVERDICT: INCORRECT")
    await vf_run(FakeModel([Reply(final(answers))]), dataset, tmp_path / "out", judge=judge)

    assert [request["model"] for request in judge.requests] == ["fake-judge", "fake-judge"]
    assert all(request["temperature"] == 0 for request in judge.requests)
    trace = only_trace(tmp_path / "out")
    assert trace.ok
    assert {id: verdict["score"] for id, verdict in trace.info["items"].items()} == {
        "1": 1.0, "2": 1.0, "3": 0.0, "4": 1.0, "5": 0.0, "6": 0.0
    }
    assert trace.info["items"]["5"]["verdict"] == "incorrect"
    assert trace.reward == pytest.approx(3 / 6)


@needs_tmp
async def test_two_trials_report_pass_at_k_pass_hat_k_and_the_unknown(tmp_path: Path) -> None:
    point = {"lat": 48.8584, "lng": 2.2945}
    case = {
        "id": 1,
        "info": "A mixed case.",
        "tasks": [
            {"id": 1, "type": "location", "prompt": "Where?", "answer": point},
            {"id": 2, "type": "temporal", "prompt": "What date?", "answer": {"date": "2013-03-01 or 2013-03-02"}},
            {"id": 3, "type": "analysis", "prompt": "What road?", "answer": "Harrowmere Bypass"},
        ],
    }
    lat, lng = inverse_haversine((point["lat"], point["lng"]), 0.7, Direction.NORTH)
    trials = [
        {"1": point, "2": {"date": "2013-03-02"}, "3": {"answer": "Harrowmere Bypass"}},
        {"1": {"lat": lat, "lng": lng}, "2": {"date": "2013-03-05"}, "3": {"answer": "The ring road"}},
    ]
    judge = FakeJudge(lambda prompt: CORRECT if "<answer>\nHarrowmere" in prompt else "REASON: Unclear.\nVERDICT: UNKNOWN")
    model = FakeModel([Reply(final(answers)) for answers in trials])
    await vf_run(model, write_split(tmp_path / "dataset", [case], {}), tmp_path / "out", "-r", "2", "-c", "1", judge=judge)
    assert len(judge.requests) == 2
    assert all(not any(m["role"] == "assistant" for m in request["messages"]) for request in model.requests)

    prices = ["--price-in", "1000000", "--price-out", "2000000", "--judge-price-in", "1000000", "--judge-price-out", "1000000"]
    report = subprocess.run(
        [sys.executable, "-m", "shungite.report", str(tmp_path / "out" / "e2e"), *prices],
        capture_output=True, text=True, check=True,
    ).stdout.splitlines()
    *row, _date, unknown = report[4].split(" | ")
    assert row == ["fake-model", "2", "66.7%", "0.0%", "$3.00 + judge $2.00", "0.750 (0.250-1.000)", "100.0%", "2"]
    assert unknown == "1"
    assert "basic/1 | 1 | location | 1, 0.5 | 1/2" in report
    assert "basic/1 | 2 | temporal | 1, 0 | 1/2" in report
    assert "basic/1 | 3 | analysis | 1, ? | 1/1" in report
    assert "Judge input tokens | 2 | 1.0" in report
