import base64
import io
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import verifiers.v1 as vf
from conftest import CASES, IMAGE_SIZES
from PIL import Image

from osintbench import OsintTaskset
from osintbench.case import AnalysisQuestion, IdentificationQuestion, LocationQuestion, TemporalQuestion, TemporalTextQuestion
from osintbench.taskset import OsintTask, OsintTasksetConfig
from osintbench.tools import OsintToolset
from shungite import Coordinates

MakeSplit = Callable[[list[dict[str, Any]], dict[str, tuple[int, int]]], OsintTaskset]


def prompt_text(task: OsintTask) -> str:
    return "\n".join([task.data.system_prompt or "", task.data.prompt_text])


def image_parts(task: OsintTask) -> list[vf.ImageUrlContentPart]:
    [message] = task.data.prompt
    return [part for part in message.content if isinstance(part, vf.ImageUrlContentPart)]


def test_every_kind_loads_by_default(tasks: dict[str, OsintTask]) -> None:
    assert list(tasks) == ["basic/1", "basic/2", "basic/3", "basic/4", "basic/5"]
    assert [q.id for q in tasks["basic/3"].data.case.questions] == ["1", "2", "3", "4"]


def test_kinds_filter_drops_other_tasks_and_emptied_cases(dataset: Path) -> None:
    config = OsintTasksetConfig(id="osintbench", dataset=dataset, kinds=("location", "temporal", "analysis"))
    tasks = {task.data.id: task for task in OsintTaskset(config)}
    assert list(tasks) == ["basic/1", "basic/3", "basic/4", "basic/5"]
    assert [q.id for q in tasks["basic/3"].data.case.questions] == ["1", "3", "4"]


def test_answers_are_typed_at_load(tasks: dict[str, OsintTask]) -> None:
    location, identification, temporal, analysis = tasks["basic/3"].data.case.questions
    assert location == LocationQuestion(id="1", prompt="Where?", reference=Coordinates(lat=-33.8567844, lng=151.2152967))
    assert identification == IdentificationQuestion(id="2", prompt="Who?", reference="Secret Name")
    assert temporal == TemporalQuestion(id="3", prompt="What date?", reference=("2013-03-01", "2013-03-02"))
    assert analysis == AnalysisQuestion(id="4", prompt="What road?", reference={"road": "Harrowmere Bypass"})
    [named] = tasks["basic/2"].data.case.questions
    assert named == IdentificationQuestion(id="1", prompt="Who is this?", reference={"name": "Hidden Person"})
    plain, round_, year = tasks["basic/4"].data.case.questions
    assert plain == AnalysisQuestion(id="1", prompt="Is it real?", reference="Fabricated sample")
    assert round_ == TemporalTextQuestion(id="2", prompt="What round?", reference="Round 7")
    assert year == TemporalQuestion(id="3", prompt="What year?", reference=("1987",))


def test_temporal_answer_shape_follows_its_reference(tasks: dict[str, OsintTask]) -> None:
    text = tasks["basic/4"].data.prompt_text
    assert '"2": {"answer": string}, "3": {"date": "YYYY-MM-DD" | "YYYY-MM" | "YYYY"}' in text


@pytest.mark.parametrize(
    ("task", "message"),
    [
        ({"id": 7, "type": "location", "prompt": "Where?", "answer": {"lat": "north", "lng": 1.0}}, "case 9 task 7"),
        ({"id": 7, "type": "analysis", "prompt": "What?", "answer": 7}, "case 9 task 7"),
        ({"id": 7, "type": "temporal", "prompt": "When?", "answer": ["2020"]}, "case 9 task 7"),
        ({"id": 7, "type": "guess", "prompt": "Huh?", "answer": "x"}, "case 9 task 7"),
    ],
)
def test_unparseable_answer_fails_naming_case_and_task(make_split: MakeSplit, task: dict[str, Any], message: str) -> None:
    taskset = make_split([{"id": 9, "info": "", "tasks": [task]}], {})
    with pytest.raises(ValueError, match=f"metadata.json: {message}"):
        list(taskset)


def test_image_names_resolve_case_insensitively_to_disk(tasks: dict[str, OsintTask]) -> None:
    task = tasks["basic/3"]
    assert task.data.case.image_files == ("3_1.JPG", "3_2.png")
    assert "3_1.JPG, 3_2.png" in task.data.prompt_text
    assert len(image_parts(task)) == 2


def test_missing_image_fails(make_split: MakeSplit) -> None:
    cases = [{"id": 9, "info": "", "images": ["images/gone.jpg"], "tasks": CASES[0]["tasks"]}]
    with pytest.raises(ValueError, match="case 9: image 'images/gone.jpg' has no file"):
        list(make_split(cases, {"other.jpg": (8, 8)}))


def test_ambiguous_image_fails(make_split: MakeSplit) -> None:
    cases = [{"id": 9, "info": "", "images": ["images/a.jpg"], "tasks": CASES[0]["tasks"]}]
    with pytest.raises(ValueError, match="matches several files"):
        list(make_split(cases, {"a.jpg": (8, 8), "A.JPG": (8, 8)}))


def test_case_without_images_has_text_only(tasks: dict[str, OsintTask]) -> None:
    task = tasks["basic/4"]
    assert task.data.case.image_files == ()
    assert image_parts(task) == []
    assert "Images" not in task.data.prompt_text


def test_images_are_downscaled_jpeg_data_urls(tasks: dict[str, OsintTask]) -> None:
    [part] = image_parts(tasks["basic/1"])
    header, encoded = part.image_url.url.split(",", 1)
    assert header == "data:image/jpeg;base64"
    with Image.open(io.BytesIO(base64.b64decode(encoded))) as image:
        assert image.format == "JPEG"
        assert image.size == (2048, 1024)


def test_prompt_lists_every_task_with_its_id_and_answer_shape(tasks: dict[str, OsintTask]) -> None:
    text = tasks["basic/3"].data.prompt_text
    assert 'Task "1" (location): Where?' in text
    assert 'Task "3" (temporal): What date?' in text
    assert 'Task "2" (identification): Who?' in text
    assert 'Task "4" (analysis): What road?' in text
    assert '{"1": {"lat": number, "lng": number}, "2": {"answer": string}, "3": {"date": "YYYY-MM-DD" | "YYYY-MM" | "YYYY"}, "4": {"answer": string}}' in text
    assert "A perfect answer is within 100 m" in text


def reference_strings(case: dict[str, Any]) -> list[str]:
    strings = []
    for task in case["tasks"]:
        answer = task["answer"]
        values = answer.values() if isinstance(answer, dict) else [answer]
        strings += [str(value) for value in values]
    return strings


@pytest.mark.parametrize("case", CASES, ids=lambda case: str(case["id"]))
def test_no_reference_answer_reaches_the_prompt(taskset: OsintTaskset, case: dict[str, Any]) -> None:
    text = "\n".join(prompt_text(task) for task in taskset)
    for reference in reference_strings(case):
        assert reference not in text


def test_toolset_gets_the_absolute_images_dir(taskset: OsintTaskset, dataset: Path) -> None:
    [toolset] = OsintTaskset.toolsets(taskset.config)
    assert isinstance(toolset, OsintToolset)
    assert toolset.config.images_dir == str((dataset / "basic" / "images").resolve())


def test_every_listed_image_exists_with_its_prompt_spelling(tasks: dict[str, OsintTask], dataset: Path) -> None:
    on_disk = set(IMAGE_SIZES)
    for task in tasks.values():
        assert set(task.data.case.image_files) <= on_disk


def test_each_rule_is_stated_once_and_dates_ask_for_precision(tasks: dict[str, OsintTask]) -> None:
    text = tasks["basic/4"].data.prompt_text
    assert text.count("- temporal:") == 1
    assert "Give at least the precision the task asks for" in text
    assert "a less precise date scores 0" in text


def test_cases_round_trip_through_json(tasks: dict[str, OsintTask]) -> None:
    for task in tasks.values():
        case = task.data.case
        assert type(case).model_validate_json(case.model_dump_json()) == case
