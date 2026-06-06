from services.search_text import (
    build_rerank_passage,
    build_sparse_index_text,
    enrich_search_query,
    normalize_search_query,
)


def test_normalize_search_query_collapses_whitespace_and_smart_quotes():
    assert (
        normalize_search_query("  Where   is\tJWT\u201cvalidated\u201d?  ")
        == 'Where is JWT"validated"?'
    )


def test_normalize_search_query_empty_after_strip():
    assert normalize_search_query("   ") == ""


def test_normalize_fixes_sign_in_typos_and_punctuation():
    query = "the user is unable to signing,where I. must check?"
    assert normalize_search_query(query) == (
        "the user is unable to sign in, where I must check?"
    )


def test_enrich_search_query_adds_auth_hints():
    enriched = enrich_search_query(
        "the user is unable to signing,where I. must check?"
    )
    assert "sign in" in enriched
    assert "login" in enriched
    assert "authenticate" in enriched


def test_build_rerank_passage_includes_auth_aliases_for_login():
    passage = build_rerank_passage(
        {"function_name": "login", "summary": "login: Authenticate user"}
    )
    assert "Keywords: sign-in" in passage


def test_build_sparse_index_text_includes_path_and_ast_hints():
    text = build_sparse_index_text(
        "UserService.create_user",
        "Creates a user record",
        file_path="/repo/sample_repo/user_service.py",
        docstring="Create a new user.\nMore detail.",
        calls=["hash_password", "db.insert"],
        parameters=[{"name": "email", "type": "str"}],
        return_type="User",
    )
    assert "UserService.create_user" in text
    assert "create user" in text
    assert "user_service.py" in text
    assert "hash_password" in text
    assert "email" in text
    assert "User" in text


def test_build_rerank_passage_structured_multiline():
    passage = build_rerank_passage(
        {
            "id": "a.py::foo",
            "function_name": "foo",
            "file_path": "/repo/a.py",
            "summary": "Does foo",
            "docstring": "Foo helper.",
            "calls": ["bar", "baz"],
        }
    )
    assert passage.startswith("Function: foo\n")
    assert "File: /repo/a.py" in passage
    assert "Summary: Does foo" in passage
    assert "Docstring: Foo helper." in passage
    assert "Calls: bar, baz" in passage
