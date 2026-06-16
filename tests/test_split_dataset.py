"""Tests for the CVE-disjoint, CWE-stratified train/holdout split.

The old split shuffled mined rows and sliced the first N for holdout, which
leaked 115/120 holdout CVEs into train (sibling methods from the same patch
commit) — so the eval measured memorization. The new split guarantees:
  * no CVE appears in both train and holdout (and no exact vulnerable string),
  * no single CVE dominates the holdout (per-CVE cap),
  * the measurable CWEs are represented (stratification),
  * gold pairs always train,
  * deterministic for a fixed seed.
"""
import pytest

from vulnfix.data.split_dataset import cwe_key, stratified_cve_split, assert_disjoint


def _row(cve, cwe, i):
    return {"cve_id": cve, "cwe": cwe, "vulnerable": f"{cve}-vuln-{i}",
            "fixed": f"{cve}-fix-{i}", "source": "mined"}


def _mined():
    rows = []
    rows += [_row("CVE-A", "CWE-89 (SQLi)", i) for i in range(3)]
    rows += [_row("CVE-B", "CWE-89 (SQLi)", i) for i in range(30)]   # mega-CVE
    rows += [_row("CVE-C", "CWE-611 (XXE)", i) for i in range(2)]
    rows += [_row("CVE-D", "CWE-502 (Deser)", i) for i in range(5)]
    rows += [_row("CVE-E", "CWE-79 (XSS)", i) for i in range(4)]
    rows += [_row("CVE-F", None, i) for i in range(2)]               # null CWE
    return rows


GOLD = [{"cve_id": None, "cwe": "CWE-89 (SQLi)", "vulnerable": "gold-v",
         "fixed": "gold-f", "source": "gold"}]


def test_cwe_key_extracts_id_or_null():
    assert cwe_key("CWE-89 (SQL Injection)") == "CWE-89"
    assert cwe_key("CWE-611") == "CWE-611"
    assert cwe_key(None) == "NULL"
    assert cwe_key("") == "NULL"


def test_train_and_holdout_are_cve_disjoint():
    train, holdout = stratified_cve_split(_mined(), GOLD, holdout_target=8,
                                          per_cve_cap=2, seed=42)
    tr = {r["cve_id"] for r in train if r["cve_id"]}
    ho = {r["cve_id"] for r in holdout if r["cve_id"]}
    assert tr & ho == set()
    assert_disjoint(train, holdout)  # must not raise


def test_per_cve_cap_bounds_holdout_contribution():
    # A CWE whose only CVE is large: holdout takes at most `cap`, drops the rest.
    mined = [_row("CVE-BIG", "CWE-200 (Info)", i) for i in range(50)]
    train, holdout = stratified_cve_split(mined, [], holdout_target=100,
                                          per_cve_cap=10, seed=42)
    assert len(holdout) == 10                       # capped, not 50
    assert all(r["cve_id"] != "CVE-BIG" for r in train)  # whole CVE held out


def test_priority_cwes_are_represented_in_holdout():
    _, holdout = stratified_cve_split(_mined(), GOLD, holdout_target=8,
                                      per_cve_cap=2, seed=42)
    ho_cwes = {cwe_key(r["cwe"]) for r in holdout}
    assert {"CWE-89", "CWE-611", "CWE-502"} <= ho_cwes


def test_priority_cwes_get_a_real_share_not_one_token_row():
    # Measurable CWEs carry the metric, so they must claim a meaningful chunk of
    # the holdout — not get starved to 1 row by big non-priority CVEs filling up.
    mined = []
    # priority CWEs only have small, fragmented CVEs ...
    for n, sz in enumerate([1, 2, 9]):
        mined += [_row(f"CVE-XXE{n}", "CWE-611 (XXE)", i) for i in range(sz)]
    for n, sz in enumerate([1, 1, 2, 8]):
        mined += [_row(f"CVE-SQL{n}", "CWE-89 (SQLi)", i) for i in range(sz)]
    # ... while non-priority CWEs have big CVEs that would otherwise fill the budget.
    for n in range(8):
        mined += [_row(f"CVE-NOISE{n}", "CWE-200 (Info)", i) for i in range(5)]
    _, holdout = stratified_cve_split(mined, [], holdout_target=30,
                                      per_cve_cap=15, seed=42)
    by = {}
    for r in holdout:
        by[cwe_key(r["cwe"])] = by.get(cwe_key(r["cwe"]), 0) + 1
    assert by.get("CWE-89", 0) >= 10
    assert by.get("CWE-611", 0) >= 10


def test_gold_always_trains_never_held_out():
    train, holdout = stratified_cve_split(_mined(), GOLD, holdout_target=8,
                                          per_cve_cap=2, seed=42)
    assert any(r["source"] == "gold" for r in train)
    assert all(r["source"] != "gold" for r in holdout)


def test_one_priority_cwe_cannot_monopolize_the_budget():
    # A single near-cap-sized priority CVE must not fill the whole holdout and
    # starve the other measurable CWEs to zero (regression for the budget-gate bug).
    mined = [_row("CVE-XXE", "CWE-611 (XXE)", i) for i in range(15)]
    mined += [_row("CVE-SQL", "CWE-89 (SQLi)", i) for i in range(3)]
    mined += [_row("CVE-DES", "CWE-502 (Deser)", i) for i in range(3)]
    _, holdout = stratified_cve_split(mined, [], holdout_target=15,
                                      per_cve_cap=15, seed=42)
    ho_cwes = {cwe_key(r["cwe"]) for r in holdout}
    assert {"CWE-611", "CWE-89", "CWE-502"} <= ho_cwes


def test_holdout_does_not_overshoot_target():
    mined = [_row(f"CVE-{n}", "CWE-89 (SQLi)", i) for n in range(20) for i in range(15)]
    _, holdout = stratified_cve_split(mined, [], holdout_target=40,
                                      per_cve_cap=15, seed=42)
    assert len(holdout) <= 40


def test_null_cve_rows_all_train_never_dropped_or_held_out():
    # Rows lacking a cve_id can't be CVE-disjoint-checked, so they must go to
    # train wholesale — never collapse into one bucket and get mass-dropped.
    mined = [_row(None, "CWE-89 (SQLi)", i) for i in range(20)]
    train, holdout = stratified_cve_split(mined, [], holdout_target=5,
                                          per_cve_cap=2, seed=42)
    assert len(holdout) == 0
    assert len([r for r in train if not r.get("cve_id")]) == 20


def test_split_is_deterministic():
    a = stratified_cve_split(_mined(), GOLD, holdout_target=8, per_cve_cap=2, seed=42)
    b = stratified_cve_split(_mined(), GOLD, holdout_target=8, per_cve_cap=2, seed=42)
    assert a == b


def test_assert_disjoint_raises_on_cve_leak():
    shared = [_row("CVE-X", "CWE-89", 0)]
    with pytest.raises(AssertionError):
        assert_disjoint(train=shared, holdout=shared)
