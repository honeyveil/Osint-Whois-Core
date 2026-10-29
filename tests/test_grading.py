import pytest

from osintbench.case import TemporalQuestion

ONE_DAY = ("2013-03-01",)
TWO_DAYS = ("2013-03-01", "2013-03-02")
MONTH = ("2013-03",)
YEAR = ("1987",)
MIXED = ("1987", "2001-06")


@pytest.mark.parametrize(
    ("reference", "date", "score"),
    [
        (ONE_DAY, "2013-03-01", 1.0),
        (ONE_DAY, "2013-03-02", 0.0),
        (ONE_DAY, "2013-03", 0.0),
        (ONE_DAY, "2013", 0.0),
        (TWO_DAYS, "2013-03-01", 1.0),
        (TWO_DAYS, "2013-03-02", 1.0),
        (TWO_DAYS, "2013-03-03", 0.0),
        (MONTH, "2013-03", 1.0),
        (MONTH, "2013-03-30", 1.0),
        (MONTH, "2013-04-01", 0.0),
        (MONTH, "2013", 0.0),
        (YEAR, "1987", 1.0),
        (YEAR, "1987-12", 1.0),
        (YEAR, "1987-01-01", 1.0),
        (YEAR, "1999", 0.0),
        (YEAR, "1999-01-01", 0.0),
        (MIXED, "1987-03-04", 1.0),
        (MIXED, "2001-06-15", 1.0),
        (MIXED, "2001", 0.0),
        (MIXED, "2001-07", 0.0),
    ],
)
def test_a_date_scores_when_at_least_as_precise_and_agreeing(reference: tuple[str, ...], date: str, score: float) -> None:
    question = TemporalQuestion(id="1", prompt="When?", reference=reference)
    assert question.score({"1": {"date": date}}) == score
    assert question.verdict({"1": {"date": date}}) == {"kind": "temporal", "answer": {"date": date}, "score": score}


@pytest.mark.parametrize("value", [None, {"date": "Mar 2013"}, {"answer": "2013-03-01"}, "2013-03-01"])
def test_an_unreadable_date_scores_zero(value: object) -> None:
    question = TemporalQuestion(id="1", prompt="When?", reference=ONE_DAY)
    assert question.score({"1": value}) == 0.0
