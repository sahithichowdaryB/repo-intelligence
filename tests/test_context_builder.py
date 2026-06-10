from pathlib import Path

import pytest

from retrieval.context_builder import ContextBuilder


@pytest.fixture
def sample_auth_file() -> str:
    return str(Path(__file__).resolve().parents[1] / "sample_repo/auth.py")


def test_context_builder_uses_line_numbers_without_parser(sample_auth_file: str):
    builder = ContextBuilder()
    chunks = [
        {
            "id": f"{sample_auth_file}::validate_jwt",
            "function_name": "validate_jwt",
            "summary": "validate_jwt: Validate JWT token",
            "file_path": sample_auth_file,
            "line_start": 1,
            "line_end": 14,
            "score": 0.95,
        }
    ]

    context = builder.build("Where is JWT validated?", chunks)

    assert "jwt.decode" in context
    assert "```python" in context


def test_context_builder_includes_metadata_and_source(sample_auth_file: str):
    builder = ContextBuilder()
    chunks = [
        {
            "id": f"{sample_auth_file}::validate_jwt",
            "function_name": "validate_jwt",
            "summary": "validate_jwt: Validate JWT token",
            "file_path": sample_auth_file,
            "score": 0.95,
        }
    ]

    context = builder.build("Where is JWT validated?", chunks)

    assert "Question: Where is JWT validated?" in context
    assert "validate_jwt" in context
    assert sample_auth_file in context
    assert "```python" in context
    assert "jwt.decode" in context


def test_context_builder_deduplicates_by_id(sample_auth_file: str):
    builder = ContextBuilder()
    chunk = {
        "id": f"{sample_auth_file}::validate_jwt",
        "function_name": "validate_jwt",
        "summary": "validate_jwt",
        "file_path": sample_auth_file,
        "score": 0.9,
    }
    context = builder.build("jwt", [chunk, dict(chunk)], max_chunks=5)
    assert context.count("[1]") == 1


def test_context_builder_respects_max_chars(sample_auth_file: str):
    builder = ContextBuilder()
    chunks = [
        {
            "id": f"{sample_auth_file}::validate_jwt",
            "function_name": "validate_jwt",
            "summary": "validate_jwt",
            "file_path": sample_auth_file,
            "score": 0.9,
        }
    ]

    context = builder.build("jwt", chunks, include_source=False, max_chars=200)

    assert len(context) <= 200
    assert "validate_jwt" in context


def test_context_builder_empty_query_raises():
    builder = ContextBuilder()
    with pytest.raises(ValueError, match="Query must not be empty"):
        builder.build("   ", [])
