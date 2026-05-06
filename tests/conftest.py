import json
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import verifiers.v1 as vf
from PIL import Image
from shungite.testing import FakeJudge
from verifiers.v1.graph import MessageNode

from osintbench import OsintTaskset
from osintbench.catalog import Catalog
from osintbench.judge import TextJudgeConfig
from osintbench.taskset import OsintTask, OsintTaskConfig, OsintTasksetConfig

UNREACHABLE_JUDGE = "http://127.0.0.1:9/v1"
CORRECT = "REASON: Same thing as the reference.\nVERDICT: CORRECT"
CATALOG = Catalog.of(
    {"openai/o3": {"id": "openai/o3", "name": "o3", "release_date": "2025-04-16"}},
    {"openai": {"id": "openai", "name": "OpenAI", "models": {"o3": {"id": "o3"}}}},
)

CASES: list[dict[str, Any]] = [
    {
        "id": 1,
        "info": "A user posted this photo.",
        "images": ["images/1.jpg"],
        "tasks": [{"id": 1, "type": "location", "prompt": "Where is this?", "answer": {"lat": 12.3456789, "lng": 98.7654321}}],
    },
    {
        "id": 2,
        "info": "Only an identification task.",
        "images": ["images/2.jpg"],
        "tasks": [{"id": 1, "type": "identification", "prompt": "Who is this?", "answer": {"name": "Hidden Person"}}],
    },
    {
        "id": 3,
        "info": "A mixed case.",
        "images": ["images/3_1.jpg", "images/3_2.png"],
        "tasks": [
            {"id": 1, "type": "location", "prompt": "Where?", "answer": {"lat": -33.8567844, "lng": 151.2152967}},
            {"id": 2, "type": "identification", "prompt": "Who?", "answer": "Secret Name"},
            {"id": 3, "type": "temporal", "prompt": "What date?", "answer": {"date": "2013-03-01 or 2013-03-02"}},
            {"id": 4, "type": "analysis", "prompt": "What road?", "answer": {"road": "Harrowmere Bypass"}},
        ],
    },
    {
        "id": 4,
        "info": "No images here.",
        "tasks": [
            {"id": 1, "type": "analysis", "prompt": "Is it real?", "answer": "Fabricated sample"},
            {"id": 2, "type": "temporal", "prompt": "What round?", "answer": {"round": "Round 7"}},
            {"id": 3, "type": "temporal", "prompt": "What year?", "answer": {"year": "1987"}},
        ],
    },
    {
        "id": 5,
        "info": "Two places.",
        "images": ["images/5.jpg"],
        "tasks": [
            {"id": 1, "type": "location", "prompt": "First place?", "answer": {"lat": 48.8583701, "lng": 2.2944813}},
            {"id": 2, "type": "location", "prompt": "Second place?", "answer": {"lat": 40.6892494, "lng": -74.0445004}},
        ],
    },
]

IMAGE_SIZES: dict[str, tuple[int, int]] = {
    "1.jpg": (3000, 1500),
    "2.jpg": (64, 64),
    "3_1.JPG": (64, 48),
    "3_2.png": (48, 64),
    "5.jpg": (64, 64),
}


def write_split(root: Path, cases: list[dict[str, Any]], images: dict[str, tuple[int, int]]) -> Path:
    split_dir = root / "basic"
    (split_dir / "images").mkdir(parents=True)
    (split_dir / "metadata.json").write_text(json.dumps({"cases": cases}))
    for name, size in images.items():
        Image.new("RGB", size, "orange").save(split_dir / "images" / name, format="PNG" if name.endswith("png") else "JPEG")
    return root


def judge_config(base_url: str = UNREACHABLE_JUDGE) -> TextJudgeConfig:
    return TextJudgeConfig(model="fake-judge", base_url=base_url, api_key_var="OSINTBENCH_FAKE_KEY")


def judged_taskset(dataset: Path, base_url: str = UNREACHABLE_JUDGE) -> OsintTaskset:
    return OsintTaskset(OsintTasksetConfig(id="osintbench", dataset=dataset, task=OsintTaskConfig(judge=judge_config(base_url))))


def by_id(taskset: OsintTaskset) -> dict[str, OsintTask]:
    return {task.data.id: task for task in taskset}


@dataclass
class Judged:
    judge: FakeJudge
    tasks: dict[str, OsintTask]


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    return write_split(tmp_path, CASES, IMAGE_SIZES)


@pytest.fixture
def taskset(dataset: Path) -> OsintTaskset:
    return judged_taskset(dataset)


@pytest.fixture
def tasks(taskset: OsintTaskset) -> dict[str, OsintTask]:
    return by_id(taskset)


@pytest.fixture
async def judged(dataset: Path) -> AsyncIterator[Judged]:
    judge = FakeJudge(lambda prompt: CORRECT)
    async with judge.serving() as base_url:
        yield Judged(judge, by_id(judged_taskset(dataset, base_url)))


@pytest.fixture
def make_split(tmp_path: Path) -> Callable[[list[dict[str, Any]], dict[str, tuple[int, int]]], OsintTaskset]:
    def make(cases: list[dict[str, Any]], images: dict[str, tuple[int, int]]) -> OsintTaskset:
        return OsintTaskset(OsintTasksetConfig(id="osintbench", dataset=write_split(tmp_path, cases, images)))

    return make


def replied(task: OsintTask, reply: str) -> vf.Trace:
    return vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="OsintTask", data=task.data),
        nodes=[
            MessageNode(parent=None, message=vf.UserMessage(content="case"), sampled=False),
            MessageNode(parent=0, message=vf.AssistantMessage(content=reply), sampled=True),
        ],
    )


def final(answers: dict[str, Any]) -> str:
    return f"My reasoning.\n\n```json\n{json.dumps(answers)}\n```"
