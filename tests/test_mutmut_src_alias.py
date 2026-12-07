# pyright: reportPrivateUsage=false
"""Tests for tests/mutmut_src_alias.py, the plugin that runs mutmut on ``src``.

Modules are built from a throwaway ``src/`` under ``tmp_path`` and executed
through the loader directly, never through ``import``, so the real ``src``
package and ``sys.modules`` stay untouched.
"""

from __future__ import annotations

import sys
from importlib.util import module_from_spec
from pathlib import Path
from types import ModuleType

import pytest

from tests import mutmut_src_alias
from tests.mutmut_src_alias import _AliasLoader, _SrcAliasFinder

# A name no real src module uses, so a leak into sys.modules is obvious.
_SHORT = "alias_probe"


@pytest.fixture
def fake_src(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Make tmp_path the cwd, with an empty ``src/`` the finder looks in."""
    (tmp_path / "src").mkdir()
    monkeypatch.chdir(tmp_path)
    return tmp_path / "src"


def _load(src: Path, body: str) -> ModuleType:
    (src / f"{_SHORT}.py").write_text(body)
    spec = _SrcAliasFinder().find_spec(f"src.{_SHORT}")
    assert spec is not None
    assert spec.loader is not None
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestFindSpec:
    @pytest.mark.parametrize(
        "fullname",
        ["os", "srcx.config", "src", "src.", "src.pkg.mod", "tests.src"],
    )
    def test_ignores_names_outside_flat_src(self, fake_src: Path, fullname: str) -> None:
        (fake_src / "config.py").write_text("")
        assert _SrcAliasFinder().find_spec(fullname) is None

    def test_ignores_missing_module(self, fake_src: Path) -> None:
        assert _SrcAliasFinder().find_spec("src.absent") is None

    def test_ignores_directory_with_module_name(self, fake_src: Path) -> None:
        (fake_src / "pkg.py").mkdir()
        assert _SrcAliasFinder().find_spec("src.pkg") is None

    def test_spec_keeps_full_name_and_uses_alias_loader(self, fake_src: Path) -> None:
        (fake_src / f"{_SHORT}.py").write_text("")
        spec = _SrcAliasFinder().find_spec(f"src.{_SHORT}")

        assert spec is not None
        assert spec.name == f"src.{_SHORT}"
        assert spec.origin == str(fake_src / f"{_SHORT}.py")
        assert isinstance(spec.loader, _AliasLoader)
        assert spec.loader.name == f"src.{_SHORT}"


class TestAliasLoader:
    def test_module_runs_under_short_name(self, fake_src: Path) -> None:
        module = _load(fake_src, "SEEN = __name__\nVALUE = 42\n")

        assert module.SEEN == _SHORT
        assert module.__name__ == _SHORT
        assert module.VALUE == 42

    def test_short_name_visible_only_while_module_runs(self, fake_src: Path) -> None:
        # A dataclass looks its module up in sys.modules by __name__ while the
        # class body runs; it must find the module being loaded.
        module = _load(
            fake_src,
            "import sys\n"
            "from dataclasses import dataclass\n"
            "SAME = sys.modules[__name__] is sys.modules.get('" + _SHORT + "')\n"
            "@dataclass\n"
            "class Point:\n"
            "    x: int\n",
        )

        assert module.SAME is True
        assert module.Point(3).x == 3
        assert _SHORT not in sys.modules

    def test_short_name_removed_when_module_raises(self, fake_src: Path) -> None:
        with pytest.raises(RuntimeError, match="boom"):
            _load(fake_src, "raise RuntimeError('boom')\n")

        assert _SHORT not in sys.modules

    def test_missing_code_raises_import_error(
        self, fake_src: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        loader = _AliasLoader(_SHORT, str(fake_src / f"{_SHORT}.py"))

        def no_code(_name: str) -> None:
            return None

        monkeypatch.setattr(loader, "get_code", no_code)

        with pytest.raises(ImportError, match=f"no code for src.{_SHORT}") as err:
            loader.exec_module(ModuleType(f"src.{_SHORT}"))

        assert err.value.name == f"src.{_SHORT}"


class TestLoadInitialConftests:
    def test_installs_finder_first_and_only_once(self, monkeypatch: pytest.MonkeyPatch) -> None:
        sentinel = object()
        monkeypatch.setattr(sys, "meta_path", [sentinel])

        mutmut_src_alias.pytest_load_initial_conftests()
        mutmut_src_alias.pytest_load_initial_conftests()

        assert len(sys.meta_path) == 2
        assert isinstance(sys.meta_path[0], _SrcAliasFinder)
        assert sys.meta_path[1] is sentinel
