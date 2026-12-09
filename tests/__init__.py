"""Test package for enterprise-llm-gateway.

This file makes `tests` an importable package rather than a bare directory.

That matters because `tests/test_router.py` imports the shared fakes with
`from tests.conftest import ExplodingProvider, FakeProvider`. An editable
install of this project exposes only the `enterprise_llm_gateway` package, not
the repository root, so the repository root is not on `sys.path` when pytest is
run as a plain `pytest` command. Without this file, pytest's default import
mode inserts `tests/` itself onto `sys.path`, the name `tests` never resolves,
and collection fails with `ModuleNotFoundError: No module named 'tests'`.

With this file, pytest walks up past `tests/` to the repository root and
inserts that instead, so both `tests.conftest` and the project package
resolve — whichever way pytest is invoked.
"""
