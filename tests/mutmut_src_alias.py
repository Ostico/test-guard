"""Pytest plugin that lets mutmut mutate this repo's flat ``src`` package.

Dev-only; loaded through ``pytest_add_cli_args`` in ``[tool.mutmut]`` and never
by a plain ``pytest`` run.

mutmut assumes a src layout (``src/<package>/mod.py``, imported as
``<package>.mod``). Here ``src`` itself is the package and the tests import
``src.config`` and friends. mutmut strips a leading ``src.`` when it builds
mutant keys, but its trampoline asserts that no module name starts with
``src.``. Loading each ``src.<mod>`` module with ``__name__ == "<mod>"`` keeps
both sides consistent while ``import src.<mod>`` keeps working.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from importlib.abc import MetaPathFinder
from importlib.machinery import ModuleSpec, SourceFileLoader
from importlib.util import spec_from_file_location
from pathlib import Path
from types import ModuleType

import pytest


class _AliasLoader(SourceFileLoader):
    def __init__(self, short_name: str, path: str) -> None:
        super().__init__(f"src.{short_name}", path)
        self._short_name = short_name

    def exec_module(self, module: ModuleType) -> None:
        code = self.get_code(self.name)
        if code is None:
            raise ImportError(f"no code for {self.name}", name=self.name)
        module.__name__ = self._short_name
        # dataclasses looks the defining module up by __name__ while the class
        # body runs, so it must be visible under the short name until then.
        sys.modules[self._short_name] = module
        try:
            exec(code, module.__dict__)  # noqa: S102
        finally:
            sys.modules.pop(self._short_name, None)


class _SrcAliasFinder(MetaPathFinder):
    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None = None,
        target: ModuleType | None = None,
    ) -> ModuleSpec | None:
        prefix, _, short = fullname.partition(".")
        if prefix != "src" or not short or "." in short:
            return None
        candidate = Path.cwd() / "src" / f"{short}.py"
        if not candidate.is_file():
            return None
        return spec_from_file_location(
            fullname, candidate, loader=_AliasLoader(short, str(candidate))
        )


@pytest.hookimpl(tryfirst=True)
def pytest_load_initial_conftests() -> None:
    """Install the finder once, before pytest loads tests/conftest.py.

    conftest.py imports ``src`` modules, so the finder must be in place first:
    this hook runs only for plugins given with ``-p``, and ``tryfirst`` puts it
    ahead of pytest's own conftest loading. A hook rather than import-time
    code, so importing the module (as its own tests do) leaves
    ``sys.meta_path`` alone.
    """
    if not any(isinstance(f, _SrcAliasFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _SrcAliasFinder())
