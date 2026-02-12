import argparse
import asyncio
import json
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from osintbench.case import JudgedQuestion
from osintbench.judge import Ruled, Ruling, TextJudge, TextJudgeConfig
from osintbench.taskset import OsintTaskset, OsintTasksetConfig


class Sample(BaseModel):
    case: str
    task: str
    answer: str
    human_label: Literal["correct", "incorrect"]


@dataclass(frozen=True)
class Calibration:
    samples: tuple[Sample, ...]
    runs: tuple[tuple[Ruling, ...], ...]

    @property
    def verdicts(self) -> list[tuple[Sample, Ruled]]:
        return [(sample, ruling.verdict) for sample, rulings in zip(self.samples, self.runs) for ruling in rulings]

    @property
    def agreement(self) -> float:
        verdicts = self.verdicts
        return sum(sample.human_label == verdict for sample, verdict in verdicts) / len(verdicts)

    @property
    def unknown_rate(self) -> float:
        verdicts = self.verdicts
        return sum(verdict == "unknown" for _, verdict in verdicts) / len(verdicts)

    @property
    def flip_rate(self) -> float:
        return sum(len({ruling.verdict for ruling in rulings}) > 1 for rulings in self.runs) / len(self.runs)

    @property
    def disagreements(self) -> list[str]:
        return [
            f"{sample.case}/{sample.task} human={sample.human_label} judge={','.join(r.verdict for r in rulings)}: {sample.answer}"
            for sample, rulings in zip(self.samples, self.runs)
            if any(r.verdict != sample.human_label for r in rulings)
        ]

    def __str__(self) -> str:
        return "\n".join(
            [
                f"samples: {len(self.samples)}, runs per sample: {len(self.runs[0])}",
                f"agreement with human labels: {self.agreement:.1%} (UNKNOWN counts as disagreement)",
                f"flip rate between runs: {self.flip_rate:.1%}",
                f"UNKNOWN rate: {self.unknown_rate:.1%}",
                *self.disagreements,
            ]
        )


def questions(dataset: Path, samples: tuple[Sample, ...]) -> list[JudgedQuestion]:
    splits = {sample.case.split("/")[0] for sample in samples}
    cases = {
        task.data.id: {q.id: q for q in task.data.case.questions}
        for split in splits
        for task in OsintTaskset(OsintTasksetConfig(id="osintbench", dataset=dataset, split=split))
    }
    found = []
    for sample in samples:
        question = cases.get(sample.case, {}).get(sample.task)
        if not isinstance(question, JudgedQuestion):
            raise ValueError(f"{sample.case} task {sample.task} is not a judge-graded task")
        found.append(question)
    return found


async def calibrate(judge: TextJudge, dataset: Path, samples: tuple[Sample, ...], k: int) -> Calibration:
    async def runs(question: JudgedQuestion, sample: Sample) -> tuple[Ruling, ...]:
        return tuple(await asyncio.gather(*(judge.rule(question.prompt, question.reference, sample.answer) for _ in range(k))))

    rulings = await asyncio.gather(*(runs(q, s) for q, s in zip(questions(dataset, samples), samples)))
    return Calibration(samples, tuple(rulings))


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m osintbench.calibrate", description="Measure the text judge against human labels.")
    parser.add_argument("samples", type=Path, help='JSONL of {"case": "basic/27", "task": "1", "answer": ..., "human_label": "correct" | "incorrect"}')
    parser.add_argument("-k", type=int, default=2, help="judge runs per sample")
    parser.add_argument("--config", type=Path, default=Path("configs/base.toml"), help="TOML holding [env.taskset.task.judge]")
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    args = parser.parse_args()
    judge = TextJudgeConfig.model_validate(tomllib.loads(args.config.read_text())["env"]["taskset"]["task"]["judge"])
    samples = tuple(Sample.model_validate_json(line) for line in args.samples.read_text().splitlines() if line.strip())
    print(asyncio.run(calibrate(TextJudge(judge), args.dataset, samples, args.k)))


if __name__ == "__main__":
    main()
