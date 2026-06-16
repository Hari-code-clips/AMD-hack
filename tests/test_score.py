"""Tests for the before/after scoring with a per-CWE table, a null-CWE fallback
split out of the headline, and the validity gate folded into 'removed'."""
from vulnfix.eval.score import score_results

ALWAYS_VALID = lambda code: True


def test_strict_removal_counts_a_cleared_valid_fix():
    cases = [{"cwe": "CWE-89 (SQLi)", "base_code": "x", "ft_code": "y"}]
    found = {"vuln_0": {"CWE-89"}, "base_0": {"CWE-89"}, "ft_0": set()}
    summary, _ = score_results(cases, found, is_valid=ALWAYS_VALID)
    s = summary["strict"]
    assert s["measurable"] == 1
    assert s["base_removed"] == 0          # base still flagged
    assert s["ft_removed"] == 1            # fine-tuned cleared it
    assert summary["strict"]["per_cwe"]["CWE-89"] == {
        "measurable": 1, "base_removed": 0, "ft_removed": 1}


def test_invalid_fix_does_not_count_as_removal():
    # Semgrep finds nothing in BOTH fixes, but the fine-tuned one is not valid
    # Java (empty/prose/truncated) — it must NOT be credited with a removal.
    cases = [{"cwe": "CWE-89 (SQLi)", "base_code": "GOOD", "ft_code": "BROKEN"}]
    found = {"vuln_0": {"CWE-89"}, "base_0": set(), "ft_0": set()}
    is_valid = lambda code: code != "BROKEN"
    summary, verdicts = score_results(cases, found, is_valid=is_valid)
    s = summary["strict"]
    assert s["base_removed"] == 1
    assert s["ft_removed"] == 0            # cleared by Semgrep but invalid -> no credit
    assert summary["validity"]["ft_invalid"] == 1
    assert summary["validity"]["ft_gated_out"] == 1   # invalidity actually flipped a removal
    assert verdicts[0]["ft_valid"] is False


def test_gated_out_excludes_invalids_that_never_affected_a_rate():
    # An invalid output on a NON-measurable case (CWE never flagged on the
    # original) never suppressed a removal — it must not inflate 'gated out'.
    cases = [{"cwe": "CWE-89 (SQLi)", "base_code": "ok", "ft_code": "BROKEN"}]
    found = {"vuln_0": set(), "base_0": set(), "ft_0": set()}  # original NOT flagged
    summary, _ = score_results(cases, found, is_valid=lambda c: c != "BROKEN")
    assert summary["validity"]["ft_invalid"] == 1      # counted as an overall invalid
    assert summary["validity"]["ft_gated_out"] == 0    # but it gated out nothing


def test_null_cwe_goes_to_any_finding_not_headline():
    cases = [{"cwe": None, "base_code": "x", "ft_code": "y"}]
    found = {"vuln_0": {"CWE-200"}, "base_0": set(), "ft_0": {"CWE-200"}}
    summary, _ = score_results(cases, found, is_valid=ALWAYS_VALID)
    assert summary["strict"]["measurable"] == 0       # excluded from headline
    a = summary["any_finding"]
    assert a["measurable"] == 1
    assert a["base_removed"] == 1
    assert a["ft_removed"] == 0


def test_unflagged_vulnerable_is_not_measurable():
    # Semgrep never flagged the original -> we cannot measure removal; exclude it.
    cases = [{"cwe": "CWE-89 (SQLi)", "base_code": "x", "ft_code": "y"}]
    found = {"vuln_0": set(), "base_0": set(), "ft_0": set()}
    summary, _ = score_results(cases, found, is_valid=ALWAYS_VALID)
    assert summary["strict"]["measurable"] == 0
    assert summary["strict"]["base_rate"] is None


def test_per_cwe_table_aggregates_multiple_cwes():
    cases = [
        {"cwe": "CWE-89 (SQLi)", "base_code": "x", "ft_code": "y"},
        {"cwe": "CWE-611 (XXE)", "base_code": "x", "ft_code": "y"},
    ]
    found = {
        "vuln_0": {"CWE-89"}, "base_0": {"CWE-89"}, "ft_0": set(),
        "vuln_1": {"CWE-611"}, "base_1": {"CWE-611"}, "ft_1": {"CWE-611"},
    }
    summary, _ = score_results(cases, found, is_valid=ALWAYS_VALID)
    per = summary["strict"]["per_cwe"]
    assert per["CWE-89"]["ft_removed"] == 1
    assert per["CWE-611"]["ft_removed"] == 0
    assert summary["strict"]["measurable"] == 2
