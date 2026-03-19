import argparse
import json
from dataclasses import dataclass
from functools import cached_property
from itertools import groupby
from operator import itemgetter
from pathlib import Path
from statistics import mode
from typing import Any, Self
from urllib.parse import urlparse

from shungite.report import Outcomes, Result, Run, average

from osintbench.case import KINDS
from osintbench.catalog import Catalog

DIGITS = {"accuracy": 3, "rate": 3}


def rounded(value: Any, digits: int | None = None) -> Any:
    match value:
        case dict():
            return {key: rounded(item, DIGITS.get(key.rpartition("_")[2])) for key, item in value.items()}
        case list():
            return [rounded(item, digits) for item in value]
        case float() if digits is not None:
            return round(value, digits)
        case _:
            return value


def accuracies(outcomes: list[Outcomes]) -> dict[str, float | None]:
    decided = [o for o in outcomes if o.decided]
    return {
        "overall_accuracy": average(o.mean_score for o in decided),
        "task_accuracy": average(o.pass_rate for o in decided),
    }


@dataclass(frozen=True)
class Entry:
    name: str
    config: dict[str, Any]
    run: Run
    tools: tuple[str, ...]

    @classmethod
    def read(cls, dir: Path) -> Self:
        config = json.loads((dir / "configs" / "resolved" / "run.json").read_text("utf-8"))
        episodes = [json.loads(line) for line in (dir / "traces.jsonl").read_text("utf-8").split("\n") if line.strip()]
        offered = dict.fromkeys(tool["name"] for episode in episodes for trace in episode["traces"] for tool in trace.get("tools", []))
        return cls(dir.name, config, Run.of(config, episodes), tuple(offered))

    @cached_property
    def result(self) -> Result:
        return Result(self.run.setup, (self.run,))

    @property
    def split(self) -> str:
        return self.config["env"]["taskset"]["split"]

    @property
    def sampling(self) -> dict[str, Any]:
        return self.config.get("sampling") or {}

    @property
    def effort(self) -> str | None:
        return self.sampling.get("reasoning_effort")

    @property
    def thinking(self) -> bool:
        return self.effort is not None or (self.sampling.get("thinking") or {}).get("type") == "enabled"

    @property
    def provider(self) -> str | None:
        return urlparse((self.config.get("client") or {}).get("base_url", "")).hostname

    @property
    def n(self) -> int:
        return len({trial.task for trial in self.run.trials})

    def as_json(self, catalog: Catalog) -> dict[str, Any]:
        result = self.result
        model = catalog[result.setup.model]
        refused = result.measures.get("refused")
        return {
            "run": self.name,
            "split": self.split,
            "model": model.id,
            "name": model.name,
            "lab": model.lab,
            "lab_name": model.lab_name,
            "released": model.released,
            "deprecated": model.deprecated,
            "provider": self.provider,
            "thinking": self.thinking,
            "effort": self.effort,
            "temperature": self.sampling.get("temperature"),
            "max_tokens": self.sampling.get("max_tokens"),
            "tools": list(self.tools),
            "date": next(iter(result.run_dates), None),
            "n": self.n,
            "total_tasks": len(result.items),
            **accuracies(list(result.items)),
            "refusal_rate": None if refused is None else refused.mean,
            "categories": [
                {"category": kind, "n": len(found)} | accuracies(found)
                for kind in KINDS
                if (found := [o for o in result.items if o.kind == kind])
            ],
        }


def site(root: Path, catalog: Catalog) -> dict[str, Any]:
    entries = [Entry.read(dir) for dir in sorted(root.iterdir()) if not dir.name.startswith(".") and (dir / "configs" / "resolved" / "run.json").is_file()]
    runs = sorted((entry.as_json(catalog) for entry in entries), key=itemgetter("split", "model", "run"))
    return rounded({
        "splits": [{"id": split, "n": mode(run["n"] for run in group)} for split, group in groupby(runs, key=itemgetter("split"))],
        "runs": runs,
    })


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m osintbench.site",
        description="Write the website's JSON of public run aggregates, with no case content.",
    )
    parser.add_argument("root", type=Path, help="responses folder")
    parser.add_argument("output", type=Path, help="JSON file to write")
    args = parser.parse_args()
    args.output.write_text(json.dumps(site(args.root, Catalog.fetch()), ensure_ascii=False, separators=(",", ":")) + "\n", "utf-8")


if __name__ == "__main__":
    main()
