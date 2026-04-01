import base64
import json
import re
import sys
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

import pandas as pd
import pydeck as pdk
import streamlit as st
import verifiers.v1 as vf
from shungite import Coordinates, Item
from shungite.report import Outcomes, Prices, Report, Result, Run, Setup, Trial
from verifiers.v1.utils.trace_store import read_episodes

from osintbench.case import Case, LocationQuestion, distance
from osintbench.taskset import CaseData

Transcript = vf.Trace[CaseData]
Color = tuple[int, int, int]
REFERENCE: Color = (230, 70, 70)
ANSWER: Color = (70, 130, 240)


def natural(text: str) -> list[int | str]:
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", text)]


def images(message: vf.Message) -> list[bytes]:
    parts = message.content if isinstance(message.content, list) else []
    return [base64.b64decode(part.image_url.url.partition(",")[2]) for part in parts if part.type == "image_url"]


@dataclass(frozen=True)
class Attempt:
    trial: Trial
    trace: Transcript

    def __post_init__(self) -> None:
        if self.trial.task != self.trace.task.data.id:
            raise ValueError(f"trial {self.trial.task} paired with trace {self.trace.task.data.id}")

    @property
    def case(self) -> Case:
        return self.trace.task.data.case

    def item(self, id: str) -> Item | None:
        return (self.trial.items or {}).get(id)


@dataclass(frozen=True)
class Board:
    report: Report
    attempts: dict[Setup, tuple[Attempt, ...]]

    @classmethod
    def read(cls, dirs: Iterable[Path]) -> Self:
        runs = [(Run.read(dir), [t for episode in read_episodes(dir, Transcript) for t in episode.traces]) for dir in dirs]
        grouped: dict[Setup, list[Attempt]] = {}
        for run, traces in runs:
            grouped.setdefault(run.setup, []).extend(Attempt(*pair) for pair in zip(run.trials, traces, strict=True))
        return cls(Report.of(run for run, _ in runs), {setup: tuple(a) for setup, a in grouped.items()})

    @property
    def cases(self) -> dict[str, Case]:
        found = {a.trace.task.data.id: a.case for attempts in self.attempts.values() for a in attempts}
        return dict(sorted(found.items(), key=lambda entry: natural(entry[0])))

    @property
    def outcomes(self) -> pd.DataFrame:
        frame = pd.DataFrame({str(r.setup): {(o.task, o.key): o for o in r.items} for r in self.report.results})
        return frame.reindex(sorted(frame.index, key=lambda row: (natural(row[0]), natural(row[1]))))

    def result(self, column: str) -> Result:
        return next(r for r in self.report.results if str(r.setup) == column)


def inline(value: object) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def mean_score(outcomes: object) -> float | None:
    return outcomes.mean_score if isinstance(outcomes, Outcomes) and outcomes.decided else None


def shade(outcomes: object) -> str:
    match outcomes:
        case Outcomes(decided=[]):
            return "background-color: rgba(128, 128, 128, 0.25)"
        case Outcomes() if outcomes.passes == len(outcomes.decided):
            return "background-color: rgba(60, 180, 90, 0.35)"
        case Outcomes() if outcomes.passes == 0:
            return "background-color: rgba(220, 70, 70, 0.35)"
        case Outcomes():
            return "background-color: rgba(230, 190, 50, 0.35)"
    return ""


def pin(point: Coordinates, label: str, color: Color) -> dict[str, Any]:
    return {"lat": point.lat, "lng": point.lng, "label": label, "color": color}


def plot(pins: list[dict[str, Any]]) -> None:
    frame = pd.DataFrame(pins)
    layer = pdk.Layer(
        "ScatterplotLayer",
        frame,
        get_position=["lng", "lat"],
        get_fill_color="color",
        get_radius=1,
        radius_min_pixels=6,
        radius_max_pixels=6,
        pickable=True,
    )
    view = pdk.data_utils.compute_view(frame[["lng", "lat"]])
    view.zoom = min(view.zoom, 12)
    st.pydeck_chart(pdk.Deck([layer], initial_view_state=view, tooltip={"text": "{label}"}))


def verdict(item: Item | None) -> None:
    if item is None:
        st.warning("Not graded: the trial errored")
        return
    extra = item.model_extra or {}
    line = " · ".join(
        [
            "unknown" if item.score is None else f"Score {item.score:g}",
            *([f"{distance(extra['km'])} off"] if "km" in extra else []),
            *([f"judge: {extra['verdict']}"] if "verdict" in extra else []),
        ]
    )
    shown = st.warning if item.passed is None else st.success if item.passed else st.error
    shown(f"{line}\n\n{extra['reason']}" if extra.get("reason") else line)


def message(sent: vf.Message) -> None:
    with st.chat_message(sent.role):
        if isinstance(sent, vf.ToolMessage):
            st.caption(sent.name or "tool")
        if isinstance(sent, vf.AssistantMessage) and sent.reasoning_content:
            with st.expander("Reasoning"):
                st.markdown(sent.reasoning_content)
        parts = sent.content if isinstance(sent.content, list) else [vf.TextContentPart(text=sent.content or "")]
        for part in parts:
            if part.type == "text" and part.text:
                (st.markdown if isinstance(sent, vf.AssistantMessage) else st.text)(part.text)
        for image in images(sent):
            st.image(image, width=320)
        for call in getattr(sent, "tool_calls", None) or []:
            st.code(f"{call.name}({call.arguments})", language="json", wrap_lines=True)


def results(board: Board) -> None:
    st.markdown(board.report.markdown(Prices()))


def matrix(board: Board) -> None:
    outcomes = board.outcomes

    def open_cell() -> None:
        if cells := st.session_state.matrix.selection.cells:
            row, column = cells[0]
            st.session_state.update(view="Cases", model=column, case=outcomes.index[row][0])

    st.dataframe(
        outcomes.map(mean_score).style.apply(lambda _: outcomes.map(shade), axis=None).format("{:.2f}", na_rep=""),
        height="content",
        key="matrix",
        on_select=open_cell,
        selection_mode="single-cell",
    )


def cases(board: Board) -> None:
    result = board.result(st.sidebar.selectbox("Model", [str(r.setup) for r in board.report.results], key="model"))
    attempts = board.attempts[result.setup]
    task = st.sidebar.radio("Case", sorted({a.trial.task for a in attempts}, key=natural), key="case")
    tries = [a for a in attempts if a.trial.task == task]
    attempt = tries[st.sidebar.number_input("Trial", 1, len(tries)) - 1] if len(tries) > 1 else tries[0]
    case = attempt.case

    pictures = images(attempt.trace.task.data.prompt[0])
    evidence, details = st.columns(2, gap="large") if pictures else (st.container(), st.container())
    with evidence:
        for image, name in zip(pictures, case.image_files):
            st.image(image, caption=name)
    with details:
        st.header(f"Case {task}")
        st.write(case.info)
        for q in case.questions:
            item = attempt.item(q.id)
            st.subheader(f"Task {q.id} · {q.kind}")
            st.markdown(f"**Prompt:** {q.prompt}")
            st.markdown(f"**Reference:** `{inline(q.model_dump(mode='json')['reference'])}`")
            st.markdown(f"**Answer:** `{inline((item.model_extra or {}).get('answer') if item else None)}`")
            verdict(item)

    located = [q for q in case.questions if isinstance(q, LocationQuestion)]
    if located:
        st.header("Locations")
        plot(
            [
                *(
                    pin(Coordinates.model_validate(answer), f"Answer · task {q.id}", ANSWER)
                    for q in located
                    if (item := attempt.item(q.id)) and (answer := (item.model_extra or {}).get("answer"))
                ),
                *(pin(q.reference, f"Reference · task {q.id}", REFERENCE) for q in located),
            ]
        )

    st.header("Transcript")
    system, *rest = attempt.trace.messages
    with st.expander("System prompt"):
        st.text(system.content)
    for sent in rest:
        message(sent)


def locations(board: Board) -> None:
    pins = [
        pin(q.reference, f"Case {task} · task {q.id}: {q.prompt}", REFERENCE)
        for task, case in board.cases.items()
        for q in case.questions
        if isinstance(q, LocationQuestion)
    ]
    if not pins:
        st.info("No location tasks in these runs.")
        return
    plot(pins)


def tasks(board: Board) -> None:
    kinds = Counter(q.kind for case in board.cases.values() for q in case.questions)
    for column, (label, value) in zip(
        st.columns(3), (("Cases", len(board.cases)), ("Tasks", kinds.total()), ("Task types", len(kinds)))
    ):
        column.metric(label, value)
    st.bar_chart(pd.Series(kinds, name="tasks"), horizontal=True)


VIEWS = {"Results": results, "Matrix": matrix, "Cases": cases, "Locations": locations, "Tasks": tasks}


@st.cache_resource
def load(dirs: tuple[Path, ...]) -> Board:
    return Board.read(dirs)


def main() -> None:
    st.set_page_config(page_title="OSINTBench", layout="wide")
    roots = [Path(arg) for arg in sys.argv[1:]] or [Path("outputs")]
    dirs = tuple(sorted({traces.parent for root in roots for traces in root.rglob("traces.jsonl")}))
    if not dirs:
        st.error(f"No traces.jsonl under {', '.join(map(str, roots))}")
        return
    board = load(dirs)
    VIEWS[st.sidebar.radio("View", list(VIEWS), key="view")](board)


if __name__ == "__main__":
    main()
