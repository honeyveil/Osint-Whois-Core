import json
import re
from typing import Annotated

from pydantic import BaseModel, ConfigDict, StringConstraints

DATE = re.compile(r"\d{4}(-(0[1-9]|1[0-2])(-(0[1-9]|[12]\d|3[01]))?)?")
PartialDate = Annotated[str, StringConstraints(pattern=f"^{DATE.pattern}$")]
Block = dict[str, object]

JSON_BLOCK = re.compile(r"```json[ \t]*\n(.*?)```", re.DOTALL)


class Answer(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True)


class DateAnswer(Answer):
    date: PartialDate

    def refines(self, reference: PartialDate) -> bool:
        return self.date.startswith(reference)


class TextAnswer(Answer):
    answer: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


def final_block(reply: str) -> Block:
    blocks = JSON_BLOCK.findall(reply)
    if not blocks:
        return {}
    try:
        value = json.loads(blocks[-1])
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}
