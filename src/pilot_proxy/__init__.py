"""Deprecated alias of :mod:`pilotproxy`, kept until the 1.0 release.

``import pilot_proxy`` returns the :mod:`pilotproxy` module itself, and ``pilot_proxy.<name>`` is served by a
meta-path finder as the module object ``pilotproxy.<name>``, so the two names never load two copies of a module.
``python -m pilot_proxy.<name>`` runs ``pilotproxy.<name>``. The first import warns once.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import sys
import warnings

OLD = "pilot_proxy"
NEW = "pilotproxy"

warnings.warn(
    "pilot_proxy is renamed pilotproxy: import pilotproxy instead. "
    "The pilot_proxy alias will be removed at the 1.0 release.",
    DeprecationWarning,
    stacklevel=2,
)


class _AliasLoader(importlib.abc.Loader):
    """Return the existing ``pilotproxy`` module for a ``pilot_proxy`` name."""

    def __init__(self, target: str) -> None:
        self.target = target
        self.target_spec = None

    def create_module(self, spec):  # type: ignore[no-untyped-def]
        module = importlib.import_module(self.target)
        self.target_spec = module.__spec__
        return module

    def exec_module(self, module) -> None:  # type: ignore[no-untyped-def]
        # The import system sets __spec__ to the alias spec; the module keeps its own.
        module.__spec__ = self.target_spec

    # runpy (python -m pilot_proxy.<name>) runs the code of the target module as __main__.
    def get_code(self, fullname: str):  # type: ignore[no-untyped-def]
        spec = importlib.util.find_spec(self.target)
        return spec.loader.get_code(self.target)

    def is_package(self, fullname: str) -> bool:
        spec = importlib.util.find_spec(self.target)
        return spec is not None and spec.submodule_search_locations is not None


class _AliasFinder(importlib.abc.MetaPathFinder):
    """Map ``pilot_proxy.<name>`` to ``pilotproxy.<name>``."""

    def find_spec(self, fullname, path=None, target=None):  # type: ignore[no-untyped-def]
        if not fullname.startswith(OLD + "."):
            return None
        new_name = NEW + fullname[len(OLD):]
        new_spec = importlib.util.find_spec(new_name)
        if new_spec is None:
            return None
        # origin is the target's file: runpy sets sys.argv[0] from it
        return importlib.machinery.ModuleSpec(
            fullname,
            _AliasLoader(new_name),
            origin=new_spec.origin,
            is_package=new_spec.submodule_search_locations is not None,
        )


if not any(isinstance(finder, _AliasFinder) for finder in sys.meta_path):
    sys.meta_path.insert(0, _AliasFinder())

sys.modules[OLD] = importlib.import_module(NEW)
