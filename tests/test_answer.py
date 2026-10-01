from typing import Any

import pytest
from conftest import final

from osintbench.answer import final_block
from osintbench.taskset import OsintTask


def answered(task: OsintTask, reply: str) -> dict[str, Any]:
    block = final_block(reply)
    return {q.id: None if (answer := q.answer_in(block)) is None else answer.model_dump() for q in task.data.case.questions}


def test_last_block_wins() -> None:
    reply = final({"1": {"lat": 1.0, "lng": 1.0}}) + "\nOn reflection:\n" + final({"1": {"lat": 2.0, "lng": 2.0}})
    assert final_block(reply) == {"1": {"lat": 2.0, "lng": 2.0}}


@pytest.mark.parametrize(
    "reply",
    [
        "No block at all. lat: 12.3456789 lng: 98.7654321",
        "```json\n{\"1\": {\"lat\": 12.3, \"lng\": 98.7}\n```",
        "```json\n[1, 2]\n```",
        final({"1": {"lat": 12.3, "lng": 98.7}}) + "\n```json\n{broken\n```",
        "```\n{\"1\": {\"lat\": 12.3, \"lng\": 98.7}}\n```",
    ],
    ids=["missing", "malformed", "not-an-object", "malformed-last", "untagged-fence"],
)
def test_unreadable_block_leaves_every_task_unanswered(tasks: dict[str, OsintTask], reply: str) -> None:
    assert answered(tasks["basic/3"], reply) == {"1": None, "2": None, "3": None, "4": None}


def test_typed_answers_are_read(tasks: dict[str, OsintTask]) -> None:
    reply = final({"1": {"lat": -33.85, "lng": 151}, "2": {"answer": "Someone"}, "3": {"date": "2013-03"}, "4": {"answer": " Bypass "}})
    assert answered(tasks["basic/3"], reply) == {
        "1": {"lat": -33.85, "lng": 151.0},
        "2": {"answer": "Someone"},
        "3": {"date": "2013-03"},
        "4": {"answer": "Bypass"},
    }


def test_unknown_task_ids_are_ignored(tasks: dict[str, OsintTask]) -> None:
    reply = final({"1": {"lat": 1.0, "lng": 2.0}, "99": {"answer": "x"}, "location": {"lat": 0, "lng": 0}})
    assert answered(tasks["basic/1"], reply) == {"1": {"lat": 1.0, "lng": 2.0}}


def test_text_temporal_reads_an_answer_not_a_date(tasks: dict[str, OsintTask]) -> None:
    assert answered(tasks["basic/4"], final({"2": {"answer": "Round 7"}, "3": {"answer": "1987"}})) == {
        "1": None,
        "2": {"answer": "Round 7"},
        "3": None,
    }


@pytest.mark.parametrize(
    ("id", "value"),
    [
        ("1", {"lat": "12.3", "lng": "98.7"}),
        ("1", {"lat": None, "lng": None}),
        ("1", {"lat": True, "lng": 1.0}),
        ("1", {"lat": 91.0, "lng": 0.0}),
        ("1", {"lat": 0.0}),
        ("1", [12.3, 98.7]),
        ("1", "12.3, 98.7"),
        ("3", {"date": "2013/03/01"}),
        ("3", {"date": "2013-13"}),
        ("3", {"date": "March 2013"}),
        ("3", {"date": 2013}),
        ("4", {"answer": "   "}),
        ("4", {"answer": 7}),
        ("4", "Bypass"),
        ("2", {"name": "Someone"}),
    ],
)
def test_wrong_types_are_unanswered(tasks: dict[str, OsintTask], id: str, value: Any) -> None:
    assert answered(tasks["basic/3"], final({id: value}))[id] is None
