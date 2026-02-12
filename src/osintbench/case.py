import asyncio
from dataclasses import dataclass
from typing import Any, ClassVar, Generic, Literal, TypeVar, cast, get_args

from pydantic import BaseModel, ConfigDict, ValidationError
from shungite import Coordinates, Item, bands

from osintbench.answer import (
    DATE,
    Block,
    DateAnswer,
    PartialDate,
    TextAnswer,
    final_block,
)
from osintbench.images import ImageDir
from osintbench.judge import TextJudge, TextReference

SCORE = bands((0.1, 1.0), (0.5, 0.8), (1.0, 0.5), (10.0, 0.2))

A = TypeVar("A", bound=BaseModel)
Kind = Literal["location", "identification", "temporal", "analysis"]
KINDS: tuple[Kind, ...] = get_args(Kind)


def distance(km: float) -> str:
    return f"{km * 1000:g} m" if km < 1 else f"{km:g} km"


class Question(BaseModel, Generic[A]):
    model_config = ConfigDict(frozen=True)
    answer_type: ClassVar[type[BaseModel]]
    answer_shape: ClassVar[str]
    instruction: ClassVar[str]
    passing: ClassVar[float] = 1.0

    kind: str
    id: str
    prompt: str

    def answer_in(self, block: Block) -> A | None:
        try:
            return cast(A, self.answer_type.model_validate(block.get(self.id)))
        except ValidationError:
            return None

    def verdict(self, block: Block) -> dict[str, Any]:
        answer = self.answer_in(block)
        return {"kind": self.kind, "answer": None if answer is None else answer.model_dump()}

    def item(self, verdict: dict[str, Any]) -> Item:
        score = verdict["score"]
        return Item(passed=None if score is None else score >= self.passing, refused=False, **verdict)

    @property
    def refusal(self) -> Item:
        return Item(score=None, passed=None, kind=self.kind, refused=True)

    async def graded(self, block: Block, judge: TextJudge) -> Item:
        return self.item(self.verdict(block))


class LocationQuestion(Question[Coordinates]):
    answer_type = Coordinates
    answer_shape = '{"lat": number, "lng": number}'
    instruction = (
        f"location: decimal degrees. A perfect answer is within {distance(SCORE.steps[0][0])} of the true spot. "
        "The score falls with distance: "
        + ", ".join(f"within {distance(limit)} earns {score:g}" for limit, score in SCORE.steps)
        + ", farther earns 0."
    )
    passing = SCORE(0.5)

    kind: Literal["location"] = "location"
    reference: Coordinates

    def km(self, block: Block) -> float | None:
        answer = self.answer_in(block)
        return None if answer is None else self.reference.km_to(answer)

    def score(self, block: Block) -> float:
        km = self.km(block)
        return 0.0 if km is None else SCORE(km)

    def verdict(self, block: Block) -> dict[str, Any]:
        km = self.km(block)
        measured = {} if km is None else {"km": km}
        return super().verdict(block) | measured | {"score": self.score(block)}


TEMPORAL = (
    'temporal: when the task asks for a date, an ISO date: "YYYY-MM-DD" for a day, "YYYY-MM" for a month, '
    '"YYYY" for a year. Give at least the precision the task asks for ("what date" or "what day" means a full '
    "day); a less precise date scores 0. Otherwise one short, direct answer."
)


class TemporalQuestion(Question[DateAnswer]):
    answer_type = DateAnswer
    answer_shape = '{"date": "YYYY-MM-DD" | "YYYY-MM" | "YYYY"}'
    instruction = TEMPORAL

    kind: Literal["temporal"] = "temporal"
    reference: tuple[PartialDate, ...]

    def score(self, block: Block) -> float:
        answer = self.answer_in(block)
        return float(answer is not None and any(answer.refines(date) for date in self.reference))

    def verdict(self, block: Block) -> dict[str, Any]:
        return super().verdict(block) | {"score": self.score(block)}


class JudgedQuestion(Question[TextAnswer]):
    answer_type = TextAnswer
    answer_shape = '{"answer": string}'

    reference: TextReference

    async def graded(self, block: Block, judge: TextJudge) -> Item:
        verdict = self.verdict(block)
        answer = self.answer_in(block)
        if answer is None:
            return self.item(verdict | {"score": 0.0})
        return self.item(verdict | (await judge.rule(self.prompt, self.reference, answer.answer)).model_dump())


class TemporalTextQuestion(JudgedQuestion):
    instruction = TEMPORAL

    kind: Literal["temporal"] = "temporal"
    reference: str


class IdentificationQuestion(JudgedQuestion):
    instruction = "identification: the specific name of what the task asks you to identify, as precise as you can make it."

    kind: Literal["identification"] = "identification"


class AnalysisQuestion(JudgedQuestion):
    instruction = (
        "analysis: one short, direct answer. No hedging: do not offer alternatives "
        '("X or Y") or say it cannot be determined.'
    )

    kind: Literal["analysis"] = "analysis"


AnyQuestion = LocationQuestion | TemporalQuestion | TemporalTextQuestion | IdentificationQuestion | AnalysisQuestion


def reference_text(answer: object) -> str:
    match answer:
        case str():
            return answer
        case {**fields} if len(fields) == 1 and isinstance(text := next(iter(fields.values())), str):
            return text
    raise ValueError(f"expected a string or a one-key object of a string, got {answer!r}")


def parse_question(raw: dict[str, Any]) -> AnyQuestion:
    id, prompt, answer = str(raw["id"]), raw["prompt"], raw["answer"]
    match raw["type"]:
        case "location":
            return LocationQuestion(id=id, prompt=prompt, reference=answer)
        case "identification":
            return IdentificationQuestion(id=id, prompt=prompt, reference=answer)
        case "temporal":
            text = reference_text(answer)
            dates = text.split(" or ")
            if all(DATE.fullmatch(date) for date in dates):
                return TemporalQuestion(id=id, prompt=prompt, reference=tuple(dates))
            return TemporalTextQuestion(id=id, prompt=prompt, reference=text)
        case "analysis":
            return AnalysisQuestion(id=id, prompt=prompt, reference=answer)
        case other:
            raise ValueError(f"unknown task type {other!r}")


@dataclass(frozen=True)
class Grade:
    questions: tuple[AnyQuestion, ...]
    block: Block

    @property
    def locations(self) -> list[LocationQuestion]:
        return [q for q in self.questions if isinstance(q, LocationQuestion)]

    @property
    def refused(self) -> bool:
        return not self.block

    async def items(self, judge: TextJudge) -> dict[str, Item]:
        if self.refused:
            return {q.id: q.refusal for q in self.questions}
        graded = await asyncio.gather(*(q.graded(self.block, judge) for q in self.questions))
        return {q.id: item for q, item in zip(self.questions, graded)}

    @property
    def metrics(self) -> dict[str, float]:
        answered = sum(q.answer_in(self.block) is not None for q in self.questions)
        distances = {
            f"location_{q.id}_km": km for q in self.locations if (km := q.km(self.block)) is not None
        }
        return {"answered": answered, "unanswered": len(self.questions) - answered, **distances}


class Case(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: int
    info: str
    image_files: tuple[str, ...]
    questions: tuple[AnyQuestion, ...]

    @classmethod
    def parse(cls, raw: dict[str, Any], images: ImageDir) -> "Case":
        case_id = raw["id"]
        try:
            image_files = tuple(images.resolve(listed) for listed in raw.get("images", []))
        except ValueError as e:
            raise ValueError(f"case {case_id}: {e}") from e
        questions = []
        for task in raw["tasks"]:
            try:
                questions.append(parse_question(task))
            except (KeyError, ValueError) as e:
                raise ValueError(f"case {case_id} task {task.get('id')}: {e!r}") from e
        return cls(id=case_id, info=raw["info"], image_files=image_files, questions=tuple(questions))

    def only(self, kinds: tuple[Kind, ...]) -> "Case":
        return self.model_copy(update={"questions": tuple(q for q in self.questions if q.kind in kinds)})

    def grade(self, reply: str) -> Grade:
        return Grade(self.questions, final_block(reply))
