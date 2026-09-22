"""Cell-type exclusion helpers - EXACT match only.

Permanent fix for the substring bug discovered in 5.6B0.5:
    "DNg11" in "DNg111"  ->  True  (WRONG)
This module makes exclusion exact-set-membership and ships a unit test.

Run test:  python -m pytest tests/test_cell_exclusion.py -q
       or: python tests/test_cell_exclusion.py
"""
from __future__ import annotations

# Dedicated motor-primitive descending cell types that MUST NOT be part of the
# steering population (escape / backward / forward / punch / kick channels).
EXCLUDED_CELL_TYPES = frozenset({
    "DNp01",   # giant-fiber escape
    "MDN",     # moonwalker / backward walking
    "DNg100",  # forward walking
    "DNg11",   # punch (arbitrary pick, no fly equivalent)
    "pIP10",   # kick
})


def is_excluded(cell_type: str) -> bool:
    """Exact cell-type membership. Never substring matching."""
    return cell_type in EXCLUDED_CELL_TYPES


def filter_excluded(cell_types):
    return [t for t in cell_types if not is_excluded(t)]


# ---------------------------------------------------------------- self test
def _self_test():
    # the exact regression that caused the bug
    assert is_excluded("DNg11") is True, "DNg11 must be excluded"
    assert is_excluded("DNg111") is False, "DNg111 must NOT be excluded"
    # other exact members
    assert is_excluded("DNp01") is True
    assert is_excluded("MDN") is True
    assert is_excluded("DNg100") is True
    assert is_excluded("pIP10") is True
    # near-miss strings that must survive
    for t in ["DNg111", "DNg11_b", "DNg100_x", "MDN_like", "DNp011", "DNa02"]:
        assert is_excluded(t) is False, f"{t} must NOT be excluded (substring trap)"
    print("test_cell_exclusion: ALL PASS")


if __name__ == "__main__":
    _self_test()
