import ast
from pathlib import Path
from typing import Any


class ASTParser:
    """Extract functions, classes, imports, and call graphs from Python source using AST."""

    def parse_file(self, file_path: Path | str) -> dict[str, Any]:
        path = Path(file_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"File not found: {path}")
        source = path.read_text(encoding="utf-8")
        return self.parse_source(source, file_path=str(path))

    def parse_source(self, source: str, file_path: str = "<string>") -> dict[str, Any]:
        try:
            tree = ast.parse(source, filename=file_path)
        except SyntaxError as exc:
            raise ValueError(f"Syntax error in {file_path}: {exc}") from exc

        visitor = _PythonASTVisitor(file_path=file_path)
        visitor.visit(tree)
        return visitor.to_dict()

    def parse_repository(
        self,
        repo_path: Path | str,
        *,
        python_files: list[Path] | None = None,
    ) -> dict[str, Any]:
        root = Path(repo_path).expanduser().resolve()
        if python_files is None:
            from parsers.repository_scanner import RepositoryScanner

            python_files = [
                path
                for path in RepositoryScanner().scan(root)
                if path.suffix == ".py"
            ]

        return {
            "repo_path": str(root),
            "file_count": len(python_files),
            "files": [self.parse_file(path) for path in sorted(python_files)],
        }


class _PythonASTVisitor(ast.NodeVisitor):
    def __init__(self, file_path: str) -> None:
        self._file_path = file_path
        self._imports: list[str] = []
        self._functions: list[dict[str, Any]] = []
        self._classes: list[dict[str, Any]] = []

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self._imports.append(alias.asname or alias.name)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.module:
            self._imports.append(node.module)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        methods: list[dict[str, Any]] = []
        for item in node.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                methods.append(_function_entry(item, class_name=node.name))

        self._classes.append(
            {
                "name": node.name,
                "line_start": node.lineno,
                "line_end": node.end_lineno or node.lineno,
                "methods": methods,
            }
        )

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._functions.append(_function_entry(node))

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._functions.append(_function_entry(node))

    def to_dict(self) -> dict[str, Any]:
        class_methods = [
            method for class_def in self._classes for method in class_def["methods"]
        ]
        return {
            "file": self._file_path,
            "imports": sorted(set(self._imports)),
            "functions": self._functions + class_methods,
            "classes": self._classes,
        }


    def _function_entry(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    *,
    class_name: str | None = None,
) -> dict[str, Any]:
    return {
        "name": node.name,
        "class_name": class_name,
        "parameters": _parameter_details(node.args),
        "return_type": _return_type(node),
        "docstring": ast.get_docstring(node),
        "calls": _extract_calls(node),
        "line_start": node.lineno,
        "line_end": node.end_lineno or node.lineno,
        "is_async": isinstance(node, ast.AsyncFunctionDef),
    }


def _parameter_details(args: ast.arguments) -> list[dict[str, str | None]]:
    details: list[dict[str, str | None]] = []

    posonly = getattr(args, "posonlyargs", [])
    positional = list(posonly) + list(args.args)
    defaults = [None] * (len(positional) - len(args.defaults)) + list(args.defaults)

    for arg, default in zip(positional, defaults, strict=True):
        entry: dict[str, str | None] = {"name": arg.arg, "type": _annotation(arg)}
        if default is not None:
            entry["default"] = ast.unparse(default)
        details.append(entry)

    for arg, default in zip(args.kwonlyargs, args.kw_defaults, strict=True):
        entry = {"name": arg.arg, "type": _annotation(arg)}
        if default is not None:
            entry["default"] = ast.unparse(default)
        details.append(entry)

    if args.vararg:
        details.append({"name": f"*{args.vararg.arg}", "type": _annotation(args.vararg)})
    if args.kwarg:
        details.append({"name": f"**{args.kwarg.arg}", "type": _annotation(args.kwarg)})

    return details


def _annotation(arg: ast.arg) -> str | None:
    if arg.annotation is None:
        return None
    return ast.unparse(arg.annotation)


def _return_type(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str | None:
    if node.returns is None:
        return None
    return ast.unparse(node.returns)


def _extract_calls(node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    calls: list[str] = []
    for child in ast.walk(node):
        if child is node:
            continue
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if isinstance(child, ast.Call):
            call_name = _call_expression(child.func)
            if call_name:
                calls.append(call_name)
    return sorted(set(calls))


def _call_expression(func: ast.expr) -> str | None:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return ast.unparse(func)
    return ast.unparse(func)
