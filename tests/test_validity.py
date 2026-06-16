"""Tests for the validity gate on the CWE-removal metric.

Semgrep reports CWE ABSENCE, so empty/prose/truncated/gutted output trivially
"has no finding" and would be miscounted as a successful fix. The gate requires
model output to at least be non-empty, parseable Java before it can count as a
removal. (Parse gate, not a compile gate — type errors need Vul4J/javac.)
"""
from vulnfix.eval.validity import is_valid_java


def test_real_method_is_valid():
    assert is_valid_java("public void f() throws Exception { g(); }")


def test_full_class_is_valid():
    assert is_valid_java("public class A { void f() { int x = 1; } }")


def test_empty_is_invalid():
    assert not is_valid_java("")


def test_whitespace_only_is_invalid():
    assert not is_valid_java("   \n\t ")


def test_prose_is_invalid():
    # The model "explained" instead of emitting code, and extract_code fell back to prose.
    assert not is_valid_java("To fix this, use a PreparedStatement instead of string concat.")


def test_truncated_code_is_invalid():
    # Unbalanced braces from a cut-off generation must not pass as a fix.
    assert not is_valid_java("public void rename(String n) { st.execu")


def test_import_prefixed_method_is_valid():
    # The natural shape of a real fix for the measurable CWEs: a method plus the
    # import it needs (PreparedStatement / DocumentBuilderFactory / a deser filter).
    # These must NOT be judged invalid just because import lines can't live inside
    # the synthetic wrapper class.
    code = ("import java.sql.PreparedStatement;\n"
            "public void rename(String n) throws Exception {\n"
            "    PreparedStatement p = c.prepareStatement(\"UPDATE u SET n=?\");\n"
            "    p.setString(1, n); p.executeUpdate();\n}")
    assert is_valid_java(code)


def test_package_prefixed_method_is_valid():
    code = ("package com.example;\n"
            "public int f() { return 1; }")
    assert is_valid_java(code)
