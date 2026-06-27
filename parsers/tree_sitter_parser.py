"""Extract functions, classes, imports, and call graphs from Python via Tree-sitter."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from tree_sitter import Language, Node, Parser

_FUNCTION_NODE_TYPES = frozenset(
    {"function_definition", "async_function_definition"}
)
_SKIP_DESCENT_TYPES = _FUNCTION_NODE_TYPES | frozenset({"class_definition"})


@lru_cache(maxsize=1)
def _python_language() -> Language:
    import tree_sitter_python as tspython

    return Language(tspython.language())


@lru_cache(maxsize=1)
def _parser() -> Parser:
    parser = Parser(_python_language())
    return parser


def _node_text(node: Node, source: bytes) -> str:
    return source[node.start_byte : node.end_byte].decode("utf-8")


def _child_by_field(node: Node, field: str) -> Node | None:
    child = node.child_by_field_name(field)
    return child


def _find_children(node: Node, node_type: str) -> list[Node]:
    return [child for child in node.children if child.type == node_type]


def _is_async_function(node: Node) -> bool:
    return node.type == "async_function_definition" or any(
        child.type == "async" for child in node.children
    )


def _parse_imports(root: Node, source: bytes) -> list[str]:
    imports: list[str] = []
    for node in root.children:
        if node.type == "import_statement":
            for child in node.children:
                if child.type in {"dotted_name", "aliased_import"}:
                    text = _node_text(child, source)
                    if child.type == "aliased_import":
                        name_node = _child_by_field(child, "name")
                        text = _node_text(name_node, source) if name_node else text
                    imports.append(text.split(" as ")[0].strip())
        elif node.type == "import_from_statement":
            module_node = _child_by_field(node, "module_name")
            if module_node is None:
                for child in node.children:
                    if child.type == "dotted_name":
                        module_node = child
                        break
            if module_node is not None:
                imports.append(_node_text(module_node, source))
    return sorted(set(imports))


def _parse_decorated_definitions(block: Node, source: bytes) -> list[tuple[Node, str | None]]:
    """Return (definition_node, class_name) for functions and classes in a block."""
    items: list[tuple[Node, str | None]] = []
    for child in block.children:
        if child.type == "decorated_definition":
            definition = None
            for inner in child.children:
                if inner.type in _FUNCTION_NODE_TYPES | {"class_definition"}:
                    definition = inner
                    break
            if definition is not None:
                if definition.type == "class_definition":
                    items.extend(_parse_class(definition, source))
                else:
                    items.append((definition, None))
        elif child.type == "class_definition":
            items.extend(_parse_class(child, source))
        elif child.type in _FUNCTION_NODE_TYPES:
            items.append((child, None))
    return items


def _parse_class(class_node: Node, source: bytes) -> list[tuple[Node, str | None]]:
    name_node = _child_by_field(class_node, "name")
    class_name = _node_text(name_node, source) if name_node else ""
    body = _child_by_field(class_node, "body")
    results: list[tuple[Node, str | None]] = [(class_node, class_name)]
    if body is None:
        return results
    for child in body.children:
        if child.type == "decorated_definition":
            for inner in child.children:
                if inner.type in _FUNCTION_NODE_TYPES:
                    results.append((inner, class_name))
        elif child.type in _FUNCTION_NODE_TYPES:
            results.append((child, class_name))
    return results


def _first_docstring(body: Node | None, source: bytes) -> str | None:
    if body is None:
        return None
    for child in body.children:
        if child.type != "expression_statement":
            break
        expr = child.children[0] if child.children else None
        if expr is None:
            break
        if expr.type == "string":
            text = _node_text(expr, source)
            return text.strip("\"' ").strip() or None
        break
    return None


def _parse_parameters(params_node: Node | None, source: bytes) -> list[dict[str, str | None]]:
    if params_node is None:
        return []
    details: list[dict[str, str | None]] = []
    for child in params_node.children:
        if child.type in {",", "(", ")", "comment"}:
            continue
        entry = _parameter_entry(child, source)
        if entry is not None:
            details.append(entry)
    return details


def _parameter_entry(node: Node, source: bytes) -> dict[str, str | None] | None:
    if node.type == "identifier":
        return {"name": _node_text(node, source), "type": None}
    if node.type in {"typed_parameter", "typed_default_parameter"}:
        name_node = _child_by_field(node, "name") or node.children[0]
        type_node = _child_by_field(node, "type")
        entry: dict[str, str | None] = {
            "name": _node_text(name_node, source),
            "type": _node_text(type_node, source) if type_node else None,
        }
        value_node = _child_by_field(node, "value")
        if value_node is not None:
            entry["default"] = _node_text(value_node, source)
        return entry
    if node.type in {"default_parameter"}:
        name_node = node.children[0]
        value_node = node.children[-1]
        return {
            "name": _node_text(name_node, source),
            "type": None,
            "default": _node_text(value_node, source),
        }
    if node.type == "list_splat_pattern":
        inner = node.children[-1]
        return {"name": f"*{_node_text(inner, source)}", "type": None}
    if node.type == "dictionary_splat_pattern":
        inner = node.children[-1]
        return {"name": f"**{_node_text(inner, source)}", "type": None}
    if node.type == "self":
        return {"name": "self", "type": None}
    return None


def _return_type(node: Node, source: bytes) -> str | None:
    type_node = _child_by_field(node, "return_type")
    if type_node is None:
        return None
    return _node_text(type_node, source)


def _call_expression(func_node: Node, source: bytes) -> str | None:
    if func_node.type == "identifier":
        return _node_text(func_node, source)
    if func_node.type == "attribute":
        return _node_text(func_node, source)
    return _node_text(func_node, source)


def _extract_calls(body: Node | None, source: bytes) -> list[str]:
    if body is None:
        return []
    calls: list[str] = []

    def walk(node: Node) -> None:
        if node is not body and node.type in _SKIP_DESCENT_TYPES:
            return
        if node.type == "call":
            func_node = _child_by_field(node, "function")
            if func_node is not None:
                name = _call_expression(func_node, source)
                if name:
                    calls.append(name)
            return
        for child in node.children:
            walk(child)

    for child in body.children:
        walk(child)
    return sorted(set(calls))


def _function_entry(
    node: Node,
    source: bytes,
    *,
    class_name: str | None = None,
) -> dict[str, Any]:
    name_node = _child_by_field(node, "name")
    body = _child_by_field(node, "body")
    return {
        "name": _node_text(name_node, source) if name_node else "",
        "class_name": class_name,
        "parameters": _parse_parameters(_child_by_field(node, "parameters"), source),
        "return_type": _return_type(node, source),
        "docstring": _first_docstring(body, source),
        "calls": _extract_calls(body, source),
        "line_start": node.start_point[0] + 1,
        "line_end": node.end_point[0] + 1,
        "is_async": _is_async_function(node),
    }


def _class_entry(class_node: Node, source: bytes) -> dict[str, Any]:
    name_node = _child_by_field(class_node, "name")
    body = _child_by_field(class_node, "body")
    methods: list[dict[str, Any]] = []
    if body is not None:
        for child in body.children:
            if child.type == "decorated_definition":
                for inner in child.children:
                    if inner.type in _FUNCTION_NODE_TYPES:
                        methods.append(
                            _function_entry(inner, source, class_name=_node_text(name_node, source))
                        )
            elif child.type in _FUNCTION_NODE_TYPES:
                methods.append(
                    _function_entry(
                        child,
                        source,
                        class_name=_node_text(name_node, source) if name_node else None,
                    )
                )
    return {
        "name": _node_text(name_node, source) if name_node else "",
        "line_start": class_node.start_point[0] + 1,
        "line_end": class_node.end_point[0] + 1,
        "methods": methods,
    }


def _has_syntax_errors(root: Node) -> bool:
    if root.has_error:
        return True
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type == "ERROR":
            return True
        stack.extend(node.children)
    return False


def _string_literal_value(node: Node, source: bytes) -> str | None:
    if node.type != "string":
        return None
    text = _node_text(node, source).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in {"'", '"'}:
        return text[1:-1]
    return text.strip("'\"")


def _is_main_guard_condition(node: Node, source: bytes) -> bool:
    """Return True for ``if __name__ == "__main__":`` (either operand order)."""
    if node.type != "comparison_operator":
        return False

    identifiers: list[str] = []
    literals: list[str] = []
    for child in node.children:
        if child.type == "identifier":
            identifiers.append(_node_text(child, source))
        elif child.type == "string":
            value = _string_literal_value(child, source)
            if value is not None:
                literals.append(value)

    return "__name__" in identifiers and "__main__" in literals


def _main_guard_block(if_node: Node) -> Node | None:
    for child in if_node.children:
        if child.type == "block":
            return child
    return None


def _parse_entry_points(root: Node, source: bytes) -> list[dict[str, Any]]:
    """Detect module-level ``if __name__ == "__main__":`` blocks."""
    entry_points: list[dict[str, Any]] = []

    for child in root.children:
        if child.type != "if_statement":
            continue

        condition: Node | None = None
        for inner in child.children:
            if inner.type == "comparison_operator":
                condition = inner
                break

        if condition is None or not _is_main_guard_condition(condition, source):
            continue

        block = _main_guard_block(child)
        if block is None:
            continue

        entry_points.append(
            {
                "kind": "main_guard",
                "line_start": child.start_point[0] + 1,
                "line_end": child.end_point[0] + 1,
                "calls": _extract_calls(block, source),
            }
        )

    return entry_points


class TreeSitterParser:
    """Extract functions, classes, imports, and call graphs from Python source."""

    def parse_file(self, file_path: Path | str) -> dict[str, Any]:
        path = Path(file_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"File not found: {path}")
        source = path.read_text(encoding="utf-8")
        return self.parse_source(source, file_path=str(path))

    def parse_source(self, source: str, file_path: str = "<string>") -> dict[str, Any]:
        source_bytes = source.encode("utf-8")
        tree = _parser().parse(source_bytes)
        root = tree.root_node
        if _has_syntax_errors(root):
            raise ValueError(f"Syntax error in {file_path}")

        imports = _parse_imports(root, source_bytes)
        module_functions: list[dict[str, Any]] = []
        classes: list[dict[str, Any]] = []

        for child in root.children:
            if child.type == "decorated_definition":
                definition = None
                for inner in child.children:
                    if inner.type in _FUNCTION_NODE_TYPES | {"class_definition"}:
                        definition = inner
                        break
                if definition is None:
                    continue
                if definition.type == "class_definition":
                    classes.append(_class_entry(definition, source_bytes))
                else:
                    module_functions.append(_function_entry(definition, source_bytes))
            elif child.type == "class_definition":
                classes.append(_class_entry(child, source_bytes))
            elif child.type in _FUNCTION_NODE_TYPES:
                module_functions.append(_function_entry(child, source_bytes))

        class_methods = [method for class_def in classes for method in class_def["methods"]]
        return {
            "file": file_path,
            "imports": imports,
            "functions": module_functions + class_methods,
            "classes": classes,
            "entry_points": _parse_entry_points(root, source_bytes),
        }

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
