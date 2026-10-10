from collections.abc import Callable

import pytest

from codemix.domain.synth import SynthRow
from codemix.synth.split import split_by_template

MakeRow = Callable[..., SynthRow]


@pytest.fixture
def rows(make_row: MakeRow) -> list[SynthRow]:
    # 40 templates, 3 rows each: a row-level split would leak templates into test.
    return [
        make_row(f"reply {t} {i}", template_id=f"tpl-{t:02d}") for t in range(40) for i in range(3)
    ]


def test_train_and_test_share_zero_template_ids(rows: list[SynthRow]) -> None:
    train, test = split_by_template(rows, test_frac=0.15, seed=0)
    train_ids = {r.template_id for r in train}
    test_ids = {r.template_id for r in test}
    assert train_ids.isdisjoint(test_ids)
    assert len(train) + len(test) == len(rows)
    assert len(test_ids) == 6  # round(0.15 * 40)


def test_split_is_deterministic(rows: list[SynthRow]) -> None:
    assert split_by_template(rows, seed=3) == split_by_template(rows, seed=3)
    assert split_by_template(rows, seed=3) != split_by_template(rows, seed=4)
    # Input order does not change which templates land in test.
    _, test = split_by_template(list(reversed(rows)), seed=3)
    assert {r.template_id for r in test} == {
        r.template_id for r in split_by_template(rows, seed=3)[1]
    }


def test_small_inputs(make_row: MakeRow) -> None:
    assert split_by_template([]) == ([], [])
    one = [make_row(template_id="only")]
    assert split_by_template(one) == (one, [])
    two = [make_row(template_id="a"), make_row(template_id="b")]
    train, test = split_by_template(two, test_frac=0.15)
    assert len(train) == 1 and len(test) == 1  # never an empty test set when it can be avoided


def test_bad_fraction(rows: list[SynthRow]) -> None:
    with pytest.raises(ValueError):
        split_by_template(rows, test_frac=1.0)
