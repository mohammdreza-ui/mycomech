import pytest

from mycomech.gem import gpr


def test_and_is_min_or_is_mean():
    tree = gpr.parse("(A and B) or C")
    assert gpr.evaluate(tree, {"A": 0.5, "B": 2.0, "C": 1.5}) == pytest.approx((0.5 + 1.5) / 2)


def test_missing_genes_count_as_one():
    assert gpr.evaluate(gpr.parse("A and B"), {"A": 0.25}) == 0.25
    assert gpr.evaluate(gpr.parse(""), {}) == 1.0


def test_nested_and_case_insensitive():
    tree = gpr.parse("YAL001C AND (YBR002W or YCR003X)")
    assert gpr.genes(tree) == {"YAL001C", "YBR002W", "YCR003X"}
    assert gpr.evaluate(tree, {"YAL001C": 3.0, "YBR002W": 1.0, "YCR003X": 3.0}) == 2.0

