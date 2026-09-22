"""Unit test for exact cell-type exclusion (regression: DNg11 vs DNg111)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from cell_exclusion import is_excluded, filter_excluded, EXCLUDED_CELL_TYPES


def test_exact_exclusion_regression():
    assert is_excluded("DNg11") is True
    assert is_excluded("DNg111") is False


def test_all_members():
    for t in ["DNp01", "MDN", "DNg100", "DNg11", "pIP10"]:
        assert is_excluded(t) is True


def test_substring_traps_survive():
    for t in ["DNg111", "DNg11_b", "DNg100_x", "MDN_like", "DNp011", "DNa02",
              "DNae002", "DNb01", "DNp54"]:
        assert is_excluded(t) is False, t


def test_filter():
    got = filter_excluded(["DNa02", "DNg11", "DNg111", "MDN", "DNae002"])
    assert got == ["DNa02", "DNg111", "DNae002"]


if __name__ == "__main__":
    test_exact_exclusion_regression()
    test_all_members()
    test_substring_traps_survive()
    test_filter()
    print("test_cell_exclusion: ALL PASS")
