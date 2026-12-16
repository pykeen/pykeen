# Contributing

Contributions, whether big or small, are appreciated! You can get involved by reporting a bug,
asking a question, suggesting a feature, or contributing code or documentation.

PyKEEN is maintained by a small team in their spare time. This guide explains what we look for in
a contribution, so that your time and ours goes into changes that get merged. The same bar applies
to everyone, including the maintainers' own pull requests.

## Issues, Questions, and Suggestions

1. Check that you have the latest version of `pykeen`, and that the problem is not already
   solved in an [existing issue](https://github.com/pykeen/pykeen/issues)
2. Questions are best asked in [GitHub Discussions](https://github.com/pykeen/pykeen/discussions)
3. For bugs and feature requests, [open a new issue](https://github.com/pykeen/pykeen/issues/new/choose),
   choose the appropriate template, and follow its instructions.
   Issues not following the template may be discarded without review.

A good bug report contains a minimal, runnable example that reproduces the problem, the
observed and the expected behavior, and the versions of `pykeen` and `torch`.

## Before You Open a Pull Request

**Pull requests welcome directly:**

- Bug fixes for an existing issue, including a regression test (see [Testing](#testing))
- Fixes to documentation, typos, broken links, or broken dataset download URLs

**Please open an issue first, and wait for a maintainer's response, for:**

- New models, interactions, losses, datasets, or other components
- New parameters or other changes to the public API
- Refactorings that span several modules
- Anything that adds a new extension point (a base class, a resolver, a callback hook)
- Any change you expect to be larger than a few hundred lines

Design questions are much cheaper to settle in an issue than in a review. Historically, large pull
requests without prior discussion have often stalled or been closed. This happened not because of
their quality, but because of a disagreement about scope or design that an issue would have
uncovered early. If you are not sure which category your change falls into, open an issue.

## What We Look For in Every Pull Request

**One concern per pull request.** Do not mix in formatting changes, renames, or other
"while I'm here" changes. They make the diff harder to review, and you can send them as a separate
pull request instead. If you notice something unrelated, mention it in the description or open an
issue.

**Tests that pin down the behavior.**

- A bug fix comes with a test that fails without the fix and passes with it
- New functionality comes with tests of its properties and invariants. Do not re-implement the
  logic under test in the test, since both would then share the same mistakes.
- New components (models, interactions, losses, regularizers, datasets, ...) need a test case;
  for most component types, meta-tests check that every registered component has one

**Documentation for user-facing changes.** Public functions and classes need docstrings. New
functionality also deserves a short example in the docs, so that users can find out about it. If
a decision is not obvious from the code, explain it, e.g., the reason for a particular constant or
tolerance.

**Reuse before you add.** PyKEEN has utilities for many recurring tasks: resolving components by
name ([`class-resolver`](https://github.com/cthoyt/class-resolver)), downloading and caching data
([`pystow`](https://github.com/cthoyt/pystow)), counting IDs, batching, and more. Check
`pykeen.utils` and existing code that does something similar before writing a new helper. Do not
copy a class to change one detail. Subclass or extend it instead.

**No speculative abstraction.** Add a base class, a resolver, or a configurable hook only when
there are at least two concrete implementations that need it. Start simple, since generalizing
later is easy.

**Readable code over clever code.** Prefer explicit `if`/`else` blocks over long ternary
expressions, `getattr`-based dispatch, or compact loops that need a second read. Use descriptive
names.

**Precise typing.** Annotate new code, including tests (`def test_something(self) -> None:`). Do
not weaken existing types, e.g., by making a guaranteed attribute `Optional`, or by replacing a
precise type with `Any`. Use `None` as the default value for optional arguments, and resolve the
actual default inside the function, so that wrappers do not need to re-import and repeat it.

**A description of the change, not the process.** Link the issue, and describe what the pull
request changes and why. Explain non-obvious decisions and anything you deliberately left out.

### Use of AI Coding Assistants

You may use AI coding assistants, but you are the author of the pull request. Before you open it,
review every line yourself, make sure you can explain each change during review, and run the
checks described below. Please mention in the description that an assistant was involved. We
apply the same bar to these pull requests as to any other. A pull request whose author cannot
answer questions about it will be closed.

## Review and Merging

- A maintainer reviews your pull request. Large or conceptual changes may take a while, since we
  want to give them proper thought.
- Please enable
  ["Allow edits from maintainers"](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/working-with-forks/allowing-changes-to-a-pull-request-branch-created-from-a-fork),
  so that we can push small fixes directly to your branch.
- CI runs for first-time contributors only after a maintainer approves it.
- Sometimes, a maintainer opens an alternative pull request that solves the problem differently,
  e.g., because the fix belongs in a more general place. This is not a judgement of your work. Your
  pull request and issue still made the fix happen.
- PyKEEN uses
  [squash merges](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/incorporating-changes-from-a-pull-request/about-pull-request-merges#squash-and-merge-your-commits),
  so the pull request title and description become the commit message. By tradition, each title
  starts with two emoji that summarize the change. Feel free to choose them, otherwise we pick
  them for you.

## Development Setup

This project uses the [GitHub Flow](https://docs.github.com/en/get-started/using-github/github-flow)
model for code contributions:

1. [Create a fork](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/working-with-forks/fork-a-repo)
   of [`pykeen/pykeen`](https://github.com/pykeen/pykeen)
2. Clone your fork with `git clone https://github.com/<your namespace here>/pykeen.git`
3. Create a branch off `master` for each pull request
4. Commit, push to your fork, and open a pull request against `pykeen/pykeen`

If `master` changes before your contribution is merged, you may need to resolve conflicts. Add the
upstream repository with `git remote add upstream https://github.com/pykeen/pykeen.git`, and merge
`upstream/master` into your branch, or use the
[GitHub UI](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/working-with-forks/syncing-a-fork).

### Checks

This project uses `tox` for running checks. Install it with `pip install tox tox-uv`. All checks
run in CI on every pull request, and passing them is required for merging. If you are unsure how
to address the feedback from one of these tools, say so in the pull request, and we will help you.

| Check                                                                       | Command           |
|-----------------------------------------------------------------------------|-------------------|
| Apply formatting with [`ruff`](https://docs.astral.sh/ruff/)                | `tox -e format`   |
| Lint code style, docstrings, and more (rules in `pyproject.toml`)           | `tox -e lint`     |
| Type-check with [`mypy`](https://mypy-lang.org/)                            | `tox -e mypy`     |
| Run the (fast) unit tests                                                   | `tox -e py`       |
| Run the doctests and documentation examples                                 | `tox -e doctests` |
| Check that the documentation builds                                         | `tox -e docs-test`|
| Check that `README.md` is up to date with its template                      | `tox -e readme`   |

You can pass arguments to `pytest`, e.g., `tox -e py -- tests/test_losses.py -k NSSA` runs a
subset of the tests. The full test suite takes a long time and a lot of memory, so run the tests
related to your change locally and let CI run the rest.

You can install [`pre-commit`](https://pre-commit.com) hooks with `pre-commit install` to apply
formatting automatically on each commit.

`README.md` is generated from `src/pykeen/templates/README.md`. Edit the template and run
`tox -e readme-build`, instead of editing `README.md` directly.

### Logging

Python's builtin `print()` should not be used (except when writing to files). This is checked by
the [`flake8-print` (T20)](https://docs.astral.sh/ruff/rules/#flake8-print-t20) plugin to `ruff`.
In a command line setting or the `main()` function of a module, use `click.echo()`. Otherwise,
use the builtin `logging` module by adding `logger = logging.getLogger(__name__)` below the
imports at the top of your file.

### Documentation

All public functions (i.e., not starting with an underscore `_`) must be documented using the
[sphinx documentation format](https://sphinx-rtd-tutorial.readthedocs.io/en/latest/docstrings.html#the-sphinx-docstring-format).
Cross-references to PyKEEN objects use the short form, e.g., ``:class:`~pykeen.models.TransE` ``.

This project uses [`sphinx`](https://www.sphinx-doc.org) to build the documentation, which is
hosted on [Read the Docs](https://pykeen.readthedocs.io). You can check that it builds with
`tox -e docs-test`, and build it locally with `tox -e docs`.

### Testing

Tests live in `tests/` and use `pytest`, with many component tests built on the
[`unittest-templates`](https://github.com/cthoyt/unittest-templates) package: adding a test case
for a new model often means subclassing an existing generic test case in `tests/cases.py`. Look at
the tests of a similar component for an example. Doctests are welcome for short usage examples.

### Python Version Compatibility

This project aims to support all versions of Python that have not passed their
end-of-life dates. After end-of-life, the version will be removed from the Trove
qualifiers in the `pyproject.toml` and from the GitHub Actions testing
configuration.

See https://endoflife.date/python for a timeline of Python release and
end-of-life dates.

## Code of Conduct

This project and everyone contributing to it is governed by
[our Code of Conduct](.github/CODE_OF_CONDUCT.md). By participating, you are expected to comply
with it.

## Acknowledgements

These code contribution guidelines are derived from
the [cthoyt/cookiecutter-snekpack](https://github.com/cthoyt/cookiecutter-snekpack)
Python package template. They're free to reuse and modify as long as they're properly acknowledged.
