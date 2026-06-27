"""Shared query normalization and document text for sparse index and reranking."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

_MAX_CALLS_IN_TEXT = 20
_MAX_PARAMS_IN_TEXT = 12

_TYPO_FIXES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bsigning\b", re.I), "sign in"),
    (re.compile(r"\bsignin\b", re.I), "sign in"),
    (re.compile(r"\bloging\b", re.I), "login"),
    (re.compile(r"\blog\s+in\b", re.I), "login"),
)

_AUTH_INTENT = re.compile(
    r"\b(?:sign\s*in|signing|signin|log\s*in|loging|login|auth(?:enticat\w*)?|"
    r"credential|password|jwt|token|unable\s+to)\b",
    re.I,
)

_ENTRY_POINT_INTENT = re.compile(
    r"\b(?:entry\s*point|entrypoint|main\s+file|startup|how\s+to\s+run|"
    r"run\s+the\s+app|start(?:s|ing)?\s+the\s+app|__main__)\b",
    re.I,
)

_IMPORT_INTENT = re.compile(
    r"\b(?:import(?:s|ed)?|uses?\s+module|depends?\s+on|dependency)\b",
    re.I,
)

_FN_SEARCH_ALIASES: dict[str, str] = {
    "login": "sign-in, authentication, credentials, password",
    "validate_jwt": "JWT, token validation, bearer authentication",
    "__entry_point__": "entry point, main, startup, __main__, run script",
}


def normalize_search_query(query: str) -> str:
    """Normalize a user query before dense/sparse embedding and reranking."""
    text = query.strip()
    if not text:
        return text
    text = (
        text.replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2018", "'")
        .replace("\u2019", "'")
    )
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r",(\S)", r", \1", text)
    text = re.sub(r"\bI\.(?=\s)", "I", text)
    for pattern, replacement in _TYPO_FIXES:
        text = pattern.sub(replacement, text)
    return text.strip()


def enrich_search_query(query: str) -> str:
    """Normalize and append lexical hints for common code-search intents."""
    text = normalize_search_query(query)
    if not text:
        return text

    hints: list[str] = []
    lower = text.lower()
    if _AUTH_INTENT.search(text):
        if re.search(r"sign|log|auth|credential|password|unable", lower):
            hints.extend(["login", "authenticate", "auth"])
        if re.search(r"jwt|token|bearer", lower):
            hints.extend(["validate_jwt", "jwt", "token"])

    if _ENTRY_POINT_INTENT.search(text):
        hints.extend(["entry point", "__entry_point__", "main", "__main__", "startup"])

    if _IMPORT_INTENT.search(text):
        hints.extend(["import", "imports", "dependency"])

    if not hints:
        return text

    seen: set[str] = set()
    unique = []
    for hint in hints:
        key = hint.lower()
        if key not in seen:
            seen.add(key)
            unique.append(hint)
    return f"{text} {' '.join(unique)}"


def _expand_identifier(name: str) -> str:
    """Emit tokens from qualified and snake_case names for lexical matching."""
    tokens: list[str] = []
    for part in name.split("."):
        if not part:
            continue
        tokens.append(part)
        for piece in part.split("_"):
            if piece:
                tokens.append(piece)
    return " ".join(tokens)


def first_docstring_line(docstring: str | None) -> str | None:
    if not docstring:
        return None
    line = docstring.strip().split("\n")[0].strip()
    return line or None


def _first_docstring_line(docstring: str | None) -> str:
    return first_docstring_line(docstring) or ""


def build_entry_point_summary(file_path: str, entry_point: dict[str, Any]) -> str:
    """Deterministic summary for a module ``if __name__ == '__main__'`` block."""
    file_name = Path(file_path).name
    calls = [str(call) for call in (entry_point.get("calls") or []) if call]
    lead = calls[0] if calls else "top-level statements"
    return (
        f"Entry point {file_name}: script starts at line {entry_point['line_start']} "
        f"via if __name__ == '__main__', first calls include {lead}"
    )


def build_import_summary(file_path: str, module_name: str) -> str:
    """Deterministic summary for a file importing a module."""
    file_name = Path(file_path).name
    return f"{file_name} imports module {module_name}"


def build_sparse_index_text(
    function_name: str,
    summary: str,
    *,
    file_path: str | None = None,
    docstring: str | None = None,
    calls: list[str] | None = None,
    parameters: list[dict[str, str | None]] | None = None,
    return_type: str | None = None,
    record_type: str = "function",
    import_module: str | None = None,
) -> str:
    """Text indexed for BM25 — names, path, summary, and AST hints."""
    parts: list[str] = [function_name, _expand_identifier(function_name), summary]

    if file_path:
        path = Path(file_path)
        parts.extend([path.name, path.stem])

    if record_type == "entry_point":
        parts.extend(["entry point", "entrypoint", "main", "__main__", "startup", "run"])
    elif record_type == "import" and import_module:
        parts.extend(["import", "imports", "dependency", import_module, _expand_identifier(import_module)])

    doc_line = _first_docstring_line(docstring)
    if doc_line and doc_line not in summary:
        parts.append(doc_line)

    if return_type:
        parts.append(return_type)

    for call in (calls or [])[:_MAX_CALLS_IN_TEXT]:
        parts.append(call)
        parts.append(_expand_identifier(call))

    for param in (parameters or [])[:_MAX_PARAMS_IN_TEXT]:
        name = param.get("name")
        if name:
            parts.append(name.lstrip("*"))

    return " ".join(part for part in parts if part).strip()


def build_rerank_passage(candidate: dict[str, Any]) -> str:
    """Structured passage for cross-encoder reranking."""
    lines: list[str] = []

    record_type = str(candidate.get("record_type") or "function").strip()
    if record_type == "entry_point":
        lines.append("Kind: entry point")
    elif record_type == "import":
        lines.append("Kind: import")

    function_name = str(candidate.get("function_name") or "").strip()
    if function_name:
        label = "Symbol" if record_type != "function" else "Function"
        lines.append(f"{label}: {function_name}")
        short_name = function_name.rsplit(".", 1)[-1]
        aliases = _FN_SEARCH_ALIASES.get(short_name)
        if aliases:
            lines.append(f"Keywords: {aliases}")

    import_module = candidate.get("import_module")
    if import_module:
        lines.append(f"Module: {import_module}")

    file_path = str(candidate.get("file_path") or "").strip()
    if file_path:
        lines.append(f"File: {file_path}")

    summary = str(candidate.get("summary") or "").strip()
    if summary:
        lines.append(f"Summary: {summary}")

    docstring = candidate.get("docstring")
    if docstring:
        doc_line = _first_docstring_line(str(docstring))
        if doc_line and doc_line != summary:
            lines.append(f"Docstring: {doc_line}")

    calls = candidate.get("calls")
    if calls:
        if isinstance(calls, str):
            call_text = calls.strip()
        else:
            call_text = ", ".join(str(c) for c in calls[:_MAX_CALLS_IN_TEXT])
        if call_text:
            lines.append(f"Calls: {call_text}")

    if not lines:
        return str(candidate.get("id") or "")

    return "\n".join(lines)
