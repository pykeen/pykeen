"""Check that the contribution guides for humans and agents stay consistent with the repository.

``CONTRIBUTING.md`` and ``AGENTS.md`` refer to commands, files, and each other. These references
silently go stale when the repository changes, e.g., when a ``tox`` environment is renamed or a
file is moved, and a stale guide misleads exactly those contributors who follow it most closely.
"""

import configparser
import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent

CONTRIBUTING = ROOT / "CONTRIBUTING.md"
AGENTS = ROOT / "AGENTS.md"
CLAUDE = ROOT / "CLAUDE.md"


#: markdown links, excluding images; group 1 is the target
MARKDOWN_LINK = re.compile(r"(?<!!)\[[^\]]*\]\(([^)\s]+)\)")
#: inline code spans which look like a repository path, e.g., `src/pykeen/utils.py`
REPOSITORY_PATH = re.compile(r"`((?:src|tests|docs|\.github)/[\w./-]+)`")
TOX_ENV = re.compile(r"\btox -e ([\w-]+)")

#: files which tell contributors which commands to run
GUIDES = [
    path
    for path in [
        CONTRIBUTING,
        AGENTS,
        ROOT / "src" / "pykeen" / "templates" / "README.md",
        *sorted((ROOT / "docs" / "source").rglob("*.rst")),
    ]
    if TOX_ENV.search(path.read_text())
]


def _tox_environments() -> set[str]:
    parser = configparser.ConfigParser(interpolation=None)
    parser.read(ROOT / "tox.ini")
    return {section.removeprefix("testenv:") for section in parser.sections() if section.startswith("testenv:")}


def test_single_contributing_guide() -> None:
    """Test that no other contributing guide shadows the one in the repository root.

    GitHub prefers ``.github/CONTRIBUTING.md`` and ``docs/CONTRIBUTING.md`` over the root one,
    so an outdated copy there would be the version contributors actually see.
    """
    assert CONTRIBUTING.is_file()
    for shadow in (ROOT / ".github" / "CONTRIBUTING.md", ROOT / "docs" / "CONTRIBUTING.md"):
        assert not shadow.exists(), f"{shadow.relative_to(ROOT)} shadows CONTRIBUTING.md on GitHub"


def test_agents_guide_builds_on_contributing_guide() -> None:
    """Test that the agent guide refers to the human guide, instead of becoming a diverging copy."""
    assert "(CONTRIBUTING.md)" in AGENTS.read_text()


def test_claude_guide_imports_agents_guide() -> None:
    """Test that Claude Code, which reads ``CLAUDE.md`` instead of ``AGENTS.md``, sees the same instructions."""
    assert CLAUDE.read_text().split() == ["@AGENTS.md"]


@pytest.mark.parametrize("path", GUIDES, ids=lambda path: str(path.relative_to(ROOT)))
def test_referenced_tox_environments_exist(path: pathlib.Path) -> None:
    """Test that each ``tox -e <name>`` command in a guide refers to an existing environment."""
    missing = set(TOX_ENV.findall(path.read_text())) - _tox_environments()
    assert not missing, f"unknown tox environments: {sorted(missing)}"


@pytest.mark.parametrize("path", [CONTRIBUTING, AGENTS], ids=lambda path: path.name)
def test_relative_links_resolve(path: pathlib.Path) -> None:
    """Test that relative links in a guide point to existing files."""
    targets = {target.split("#")[0] for target in MARKDOWN_LINK.findall(path.read_text())}
    relative = {target for target in targets if target and "://" not in target and not target.startswith("mailto:")}
    missing = sorted(target for target in relative if not (ROOT / target.lstrip("/")).exists())
    assert not missing, f"broken relative links: {missing}"


@pytest.mark.parametrize("path", [CONTRIBUTING, AGENTS], ids=lambda path: path.name)
def test_referenced_repository_paths_exist(path: pathlib.Path) -> None:
    """Test that repository paths mentioned in a guide, e.g., `tests/cases.py`, exist."""
    missing = sorted(p for p in set(REPOSITORY_PATH.findall(path.read_text())) if not (ROOT / p).exists())
    assert not missing, f"missing paths: {missing}"
