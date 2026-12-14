"""Importable name for the upstream Beatrice trainer (``beatrice_trainer/__main__.py``).

The training script loads upstream with :func:`beatrice_compat.load_module` and registers it
as ``beatrice_core``. On Windows and macOS, PyTorch ``DataLoader`` workers are *spawned* as
fresh Python processes; when they unpickle the dataset they ``import beatrice_core`` and need
a real module by that name. This file is it: it loads the same upstream file the same way
(the checkout directory comes from ``$BEATRICE_DIR``, which ``load_module`` sets for child
processes) and replaces itself in ``sys.modules`` with the loaded module.
"""
import importlib.util
import sys

import beatrice_compat as _bc

_bc.patch_torchaudio()
_path = _bc.default_dir()
_spec = importlib.util.spec_from_file_location("beatrice_core", _path / "beatrice_trainer" / "__main__.py")
_mod = importlib.util.module_from_spec(_spec)
sys.modules["beatrice_core"] = _mod
_spec.loader.exec_module(_mod)
_mod.BEATRICE_DIR = _path
