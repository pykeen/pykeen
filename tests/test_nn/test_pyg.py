"""Tests for the lazy import of PyTorch Geometric."""

import pathlib
import subprocess
import sys

import pykeen.nn.pyg

from ..utils import needs_packages

_IMPORT_SCRIPT = """
import sys

sys.path.insert(0, sys.argv[1])
import pykeen.cli, pykeen.models, pykeen.nn.pyg
"""


def test_import_without_loading_pyg(tmp_path: pathlib.Path) -> None:
    """Test that PyKEEN can be imported even if the installed version of PyG is broken."""
    # a stand-in which shadows an installed PyG, and fails like PyG 2.8.1 does with torch 2.16
    package = tmp_path.joinpath("torch_geometric")
    package.mkdir()
    package.joinpath("__init__.py").write_text("raise AttributeError('incompatible version')")
    # use a fresh interpreter, since other tests may already have imported PyKEEN or PyG
    process = subprocess.run(  # noqa: S603
        [sys.executable, "-c", _IMPORT_SCRIPT, str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert process.returncode == 0, process.stderr


@needs_packages("torch_geometric")
def test_layer_resolver() -> None:
    """Test that the lazily created resolver is available as module attribute."""
    from torch_geometric.nn.conv import GCNConv

    assert pykeen.nn.pyg.layer_resolver.lookup("gcn") is GCNConv
    assert pykeen.nn.pyg.layer_resolver is pykeen.nn.pyg.layer_resolver
