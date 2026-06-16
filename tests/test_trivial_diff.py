"""Tests for the trivial-diff filter that drops throws-only / whitespace-only
mined pairs (they teach 'fix CWE-X = delete a throws clause' — label noise)."""
from vulnfix.data.build_java_dataset import normalize_for_triviality, is_trivial_diff


def test_whitespace_only_change_is_trivial():
    before = "void f() {\n    g();\n}"
    after = "void f() { g(); }"
    assert is_trivial_diff(before, after)


def test_throws_clause_only_change_is_trivial():
    before = "void read(InputStream in) throws IOException, SQLException { in.read(); }"
    after = "void read(InputStream in) { in.read(); }"
    assert is_trivial_diff(before, after)


def test_real_security_fix_is_not_trivial():
    before = 'st.executeUpdate("UPDATE u SET n = \'" + name + "\'");'
    after = 'PreparedStatement p = c.prepareStatement("UPDATE u SET n = ?"); p.setString(1, name);'
    assert not is_trivial_diff(before, after)


def test_identical_is_trivial():
    assert is_trivial_diff("int x = 1;", "int x = 1;")


def test_normalize_collapses_whitespace_and_strips_throws():
    assert normalize_for_triviality("a()   throws  E {\n b(); }") == "a() { b(); }"


def test_identifier_containing_throws_is_not_eaten():
    # `throws` as a substring of an identifier must NOT trigger the clause strip,
    # or a real change inside such a statement gets dropped as "trivial".
    before = "boolean throwsOnError = parseFlag(input, UNSAFE_MODE);"
    after = "boolean throwsOnError = parseFlag(input, SAFE_MODE);"
    assert not is_trivial_diff(before, after)


def test_real_signature_throws_clause_still_stripped():
    # A genuine throws-clause-only change is still trivial (word-boundary intact).
    before = "void f(int x) throws IOException { use(x); }"
    after = "void f(int x) { use(x); }"
    assert is_trivial_diff(before, after)
