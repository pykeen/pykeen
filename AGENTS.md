# AGENTS.md

Instructions for AI coding agents working on PyKEEN. The human-facing guide is
[CONTRIBUTING.md](CONTRIBUTING.md). Read it first: its sections "Before You Open a Pull Request"
and "What We Look For in Every Pull Request" are the review bar for all changes, whether written
by a person or an agent. This file adds what an agent needs on top of it, and does not repeat it.

## Project

PyKEEN is a Python library for training and evaluating knowledge graph embedding models, built on
PyTorch. The source is in `src/pykeen/`, tests are in `tests/`, and Sphinx documentation is in
`docs/source/`. Components (models, interactions, losses, datasets, ...) are looked up by name with
[`class-resolver`](https://github.com/cthoyt/class-resolver); each component package defines a
`*_resolver` in its `__init__.py`.

## Commands

| Purpose                        | Command                                   |
|--------------------------------|-------------------------------------------|
| Format                         | `tox -e format`                           |
| Lint                           | `tox -e lint`                             |
| Type-check                     | `tox -e mypy`                             |
| Run a subset of tests          | `tox -e py -- tests/test_losses.py -k X`  |
| Check that the docs build      | `tox -e docs-test`                        |
| Check that README.md is in sync | `tox -e readme`                          |

- Run the tests that cover your change, not the whole suite: the full suite takes a long time and
  can exhaust the memory of a developer machine. CI runs everything.
- Do not run experiments that probe GPU memory limits (e.g., provoking out-of-memory errors)
  without asking first. They can take down the whole machine.
- `tox` installs the CPU build of `torch`, so the tests do not need a GPU.

## Scope of a Change

- If the task is a new component, a public API change, a cross-module refactoring, or larger than
  a few hundred lines, and there is no issue in which a maintainer agreed to the approach, stop and
  draft an issue instead of code (see CONTRIBUTING.md).
- Change only what the task requires. Do not reformat, rename, or "improve" unrelated code, and do
  not fix unrelated problems you notice on the way. List them in your final message instead.
- Follow the existing style of the file you edit, including its imports: if it uses
  `from unittest_templates import GenericTestCase`, keep doing so. Do not switch it to
  `import unittest_templates`, or the other way around.
- Before you finish, read your complete diff against `master` and revert every hunk the task does not
  need. Reviewers notice incidental changes immediately, and they make the rest of the diff harder
  to trust.
- Do not add a base class, a resolver, a hook, or a configuration option that has only one user.

## Conventions That Are Easy to Get Wrong

- **Reuse:** search for an existing helper before writing one (`pykeen.utils`,
  `pykeen.typing`, the `*_resolver`s, `pystow` for downloads). Use the constants in
  `pykeen.constants` and `pykeen.typing`, e.g., `COLUMN_HEAD`, instead of literals.
- **Typing:** do not add `Any`, `cast`, `# type: ignore`, or `Optional` to silence a type checker.
  Fix the types instead. Annotate test functions with `-> None`, since mypy also checks `tests/`.
- **Defaults:** optional arguments default to `None`, and the actual default is resolved in the
  function body.
- **Readability:** prefer explicit `if`/`else` over long ternaries, `getattr` dispatch, or
  compact one-liners. Give constants a name and a comment that explains the value.
- **Logging:** never use `print()` in `src/`. Use `logger = logging.getLogger(__name__)`.
- **Docs:** docstrings use the Sphinx format. Cross-references use the short form
  ``:class:`~pykeen.models.TransE` ``. If you change user-facing behavior, update the docs in
  `docs/source/` as well.
- **README:** `README.md` is generated. Edit `src/pykeen/templates/README.md` and run
  `tox -e readme-build`.
- **Datasets:** new datasets download through `pystow` and are loaded lazily, i.e., not at
  import time. Their docstrings end with a `docdata` section containing the dataset statistics,
  which the tests check.

## Tests

- A bug fix needs a regression test that fails on `master` and passes with the fix. Check that it
  actually fails without the fix.
- Assert properties and invariants. Do not re-implement the code under test in the test.
- For a new component, subclass the matching generic test case in `tests/cases.py`. Meta-tests
  fail if a registered component has no test case.
- `tests/test_meta_introspection.py` and `tests/test_meta_repository.py` contain package- and
  repository-wide checks. Known violations are marked as strict `xfail`. If you fix one, remove the
  mark.

## Pull Requests

- The title starts with two emoji, and the title and description become the squash commit
  message.
- Describe the change and the reasons for it, not how you arrived at it. Leave out narratives
  ("while doing X, I found Y") and recaps of which checks you ran.
- State that an AI coding assistant was involved.
- Do not open pull requests, push, or comment on issues or pull requests unless the human you are
  working for has asked you to. Never post on their behalf without their approval of the content.
