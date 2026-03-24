import json
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import verifiers.v1 as vf

from osintbench.case import KINDS, Case, Kind
from osintbench.images import ImageDir
from osintbench.judge import TextJudge, TextJudgeConfig
from osintbench.prompt import SYSTEM_PROMPT, user_message
from osintbench.tools import CacheMode, OsintToolsConfig, OsintToolset


class CaseData(vf.TaskData):
    case: Case


class OsintTaskConfig(vf.TaskConfig):
    judge: TextJudgeConfig | None = None


class OsintTask(vf.Task[CaseData, vf.State, OsintTaskConfig]):
    @vf.metric
    async def answers(self, trace: vf.Trace) -> dict[str, float]:
        return self.data.case.grade(trace.last_reply).metrics

    @vf.reward
    async def verdicts(self, trace: vf.Trace) -> dict[str, float]:
        grade = self.data.case.grade(trace.last_reply)
        items = await grade.items(TextJudge(self.config.judge, trace))
        trace.info["items"] = {id: item.model_dump() for id, item in items.items()}
        if not grade.refused and (undecided := [id for id, item in items.items() if not item.decided]):
            trace.drop(f"text judge returned UNKNOWN for task {', '.join(undecided)}")
        return {f"{item.kind}_{id}": item.score / len(items) for id, item in items.items() if item.score is not None}


class OsintTasksetConfig(vf.TasksetConfig):
    dataset: Path = Path("dataset")
    split: Literal["basic", "advanced"] = "basic"
    kinds: tuple[Kind, ...] = KINDS
    cache: CacheMode = "record"
    task: OsintTaskConfig = OsintTaskConfig()

    @property
    def split_dir(self) -> Path:
        return self.dataset / self.split

    @property
    def images(self) -> ImageDir:
        return ImageDir(self.split_dir / "images")

    @property
    def tool_cache(self) -> Path:
        return self.split_dir / "tool-cache"


class OsintTaskset(vf.Taskset[OsintTask, OsintTasksetConfig]):
    def load(self) -> Iterator[OsintTask]:
        metadata_path = self.config.split_dir / "metadata.json"
        images = self.config.images
        try:
            parsed = [
                Case.parse(raw, images).only(self.config.kinds)
                for raw in json.loads(metadata_path.read_text())["cases"]
            ]
        except ValueError as e:
            raise ValueError(f"{metadata_path}: {e}") from e
        for case in (case for case in parsed if case.questions):
            yield OsintTask(
                CaseData(
                    id=f"{self.config.split}/{case.id}",
                    system_prompt=SYSTEM_PROMPT,
                    prompt=[user_message(case, images)],
                    case=case,
                ),
                self.config.task,
            )

    @classmethod
    def toolsets(cls, config: OsintTasksetConfig) -> list[vf.Toolset]:
        return [
            OsintToolset(
                OsintToolsConfig(
                    images_dir=str(config.images.path.resolve()),
                    cache_dir=str(config.tool_cache.resolve()),
                    cache=config.cache,
                )
            )
        ]
