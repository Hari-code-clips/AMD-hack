"""Validity gate for the CWE-removal metric.

Semgrep reports CWE ABSENCE, so empty output, prose, truncated/garbage code, or
a method gutted to nothing all trivially have "no finding" and would otherwise
be scored as a successful fix. This gate requires the model's output to at least
be NON-EMPTY, PARSEABLE Java with real content before it can count as removing a
CWE — closing the cheapest ways the metric can be gamed.

This is a PARSE gate (pure-Python `javalang`), NOT a compile gate: it rejects
empty/prose/truncated/unbalanced output but cannot catch type errors (e.g.
returning a value from a void method). Full functional verification — compile +
run the Proof-of-Vulnerability test — is Vul4J's job (deferred, see RESEARCH.md).

Known false-negatives (legitimate Java judged invalid): a standalone annotation
type (`@interface`) and Java-17 `sealed`/`permits` types (javalang's grammar
predates them). Both are absent from our CWE-89/611/502 vuln-fix data and
implausible as fix outputs, so they don't affect the metric — noted for honesty.
"""
from __future__ import annotations

import re

try:
    import javalang
except ImportError:  # eval-only dependency (see requirements-eval.txt)
    javalang = None

_TYPE_DECL_RE = re.compile(
    r"^\s*(?:public\s+|final\s+|abstract\s+)*\s*(?:class|interface|enum)\b", re.M
)
# package / import declarations are legal at compilation-unit top level but
# ILLEGAL inside a class body, so they must be stripped before wrapping a bare
# member — otherwise a real fix that adds `import java.sql.PreparedStatement;`
# would fail to parse and be wrongly judged invalid.
_PKG_IMPORT_RE = re.compile(r"^\s*(?:package|import)\b[^\n;]*;[ \t]*\n?", re.M)


def _wrap(code: str) -> str:
    """A bare method/field snippet must live inside a type to parse. If it already
    declares a type, parse as-is; otherwise strip leading package/import lines (not
    valid inside a class body) and wrap the remaining member in a synthetic class."""
    if _TYPE_DECL_RE.search(code):
        return code
    body = _PKG_IMPORT_RE.sub("", code).strip()
    return f"class Snippet {{\n{body}\n}}\n"


def is_valid_java(code: str) -> bool:
    """True iff `code` is non-empty and parses as Java carrying real content
    (a method, constructor, or field) — not prose, empty, or truncated output."""
    if javalang is None:
        raise RuntimeError(
            "javalang not installed — pip install -r requirements-eval.txt"
        )
    if not code or not code.strip():
        return False
    try:
        tree = javalang.parse.parse(_wrap(code))
    except Exception:
        return False  # prose, truncated, unbalanced, or otherwise unparseable
    has_member = (
        any(tree.filter(javalang.tree.MethodDeclaration))
        or any(tree.filter(javalang.tree.ConstructorDeclaration))
        or any(tree.filter(javalang.tree.FieldDeclaration))
    )
    return has_member
