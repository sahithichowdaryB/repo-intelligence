from pathlib import Path

import pytest

from parsers import TreeSitterParser
from services import PythonParserService


def test_parse_file_extracts_module_functions():
    result = TreeSitterParser().parse_file(
        Path(__file__).resolve().parents[1] / "sample_repo/auth.py"
    )

    assert result["file"].endswith("sample_repo/auth.py")
    assert "jwt" in result["imports"]

    module_functions = [fn for fn in result["functions"] if fn["class_name"] is None]
    assert {fn["name"] for fn in module_functions} == {"validate_jwt", "login"}

    validate = next(fn for fn in module_functions if fn["name"] == "validate_jwt")
    assert validate["parameters"] == [{"name": "token", "type": None}]
    assert validate["return_type"] is None
    assert validate.get("docstring") is None or "JWT" in validate["docstring"]
    assert len(validate["calls"]) > 0
    assert validate["line_start"] >= 1

    login = next(fn for fn in module_functions if fn["name"] == "login")
    assert login["parameters"] == [
        {"name": "email", "type": None},
        {"name": "password", "type": None},
    ]
    assert "validate_jwt" in login["calls"]


def test_parse_file_extracts_class_methods():
    result = TreeSitterParser().parse_file(
        Path(__file__).resolve().parents[1] / "sample_repo/user_service.py"
    )

    assert len(result["classes"]) == 1
    user_service = result["classes"][0]
    assert user_service["name"] == "UserService"

    create_user = next(
        fn for fn in result["functions"] if fn["name"] == "create_user"
    )
    assert create_user["class_name"] == "UserService"
    assert create_user["parameters"] == [
        {"name": "self", "type": None},
        {"name": "name", "type": None},
        {"name": "email", "type": None},
    ]
    assert "hash" in create_user["calls"]


def test_parse_file_extracts_imports(tmp_path: Path):
    source = """
import os
from typing import Optional
from pathlib import Path as PathAlias

def handler(value: str) -> Optional[str]:
    return os.getenv(value)
"""
    result = TreeSitterParser().parse_source(source)

    assert result["imports"] == ["os", "pathlib", "typing"]
    handler = result["functions"][0]
    assert handler["name"] == "handler"
    assert handler["return_type"] == "Optional[str]"
    assert handler["parameters"][0] == {"name": "value", "type": "str"}
    assert handler["calls"] == ["os.getenv"]


def test_parse_repository(sample_repo_via_parser: Path):
    result = PythonParserService().parse_repository(sample_repo_via_parser)

    assert result["file_count"] == 3
    all_functions = {fn["name"] for file_result in result["files"] for fn in file_result["functions"]}
    all_classes = {cls["name"] for file_result in result["files"] for cls in file_result["classes"]}
    assert "validate_jwt" in all_functions
    assert "UserService" in all_classes


def test_parse_invalid_syntax(tmp_path: Path):
    bad_file = tmp_path / "bad.py"
    bad_file.write_text("def broken(:\n")
    with pytest.raises(ValueError, match="Syntax error"):
        TreeSitterParser().parse_file(bad_file)


def test_parse_entry_point_main_guard():
    source = '''
def helper():
    pass

if __name__ == "__main__":
    wishme()
    helper()
'''
    result = TreeSitterParser().parse_source(source)

    assert len(result["entry_points"]) == 1
    entry = result["entry_points"][0]
    assert entry["kind"] == "main_guard"
    assert entry["line_start"] == 5
    assert entry["calls"] == ["helper", "wishme"]


def test_parse_entry_point_absent_when_no_main_guard():
    source = """
def run():
    start()
"""
    result = TreeSitterParser().parse_source(source)
    assert result["entry_points"] == []


def test_parse_jarvis_entry_point():
    jarvis_path = Path(__file__).resolve().parents[1] / "sample_repo/Jarvis/jarvis.py"
    if not jarvis_path.is_file():
        pytest.skip("sample Jarvis repo not present")

    result = TreeSitterParser().parse_file(jarvis_path)

    assert len(result["entry_points"]) == 1
    entry = result["entry_points"][0]
    assert entry["kind"] == "main_guard"
    assert entry["line_start"] == 149
    assert "wishme" in entry["calls"]
    assert "takecommand" in entry["calls"]


@pytest.fixture
def sample_repo_via_parser() -> Path:
    return Path(__file__).resolve().parents[1] / "sample_repo"
