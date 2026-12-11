"""Minimal test runner for the interim Python 3.10 env, where pytest 9.2 crashes on startup.

Runs every test_* function (with @pytest.mark.parametrize cases and tmp_path) in the listed modules.
Usage: PYTHONIOENCODING=utf-8 .venv310/Scripts/python scripts/run_tests_py310.py [tests.module ...]
"""
import sys, inspect, tempfile, traceback, importlib
from pathlib import Path
sys.path.insert(0, ".")
ok = fail = 0
ALL = ["tests.test_normalize", "tests.test_phase3_pipeline", "tests.test_phase3_training", "tests.test_conformer",
       "tests.test_kaggle_extend", "tests.test_hybrid", "tests.test_infra_diag"]
# optional module names on the command line, e.g. tests.test_hybrid (the GPU env has torchaudio, not pyarrow)
for modname in sys.argv[1:] or ALL:
    m = importlib.import_module(modname)
    for name, fn in inspect.getmembers(m, inspect.isfunction):
        if not name.startswith("test_") or fn.__module__ != modname: continue
        cases = [{}]
        for mk in getattr(fn, "pytestmark", []):
            if mk.name == "parametrize":
                argn, vals = mk.args[0], mk.args[1]
                names = [a.strip() for a in argn.split(",")]
                cases = [dict(zip(names, v if len(names) > 1 else (v,))) for v in vals]
        for kw in cases:
            if "tmp_path" in inspect.signature(fn).parameters:
                kw = dict(kw, tmp_path=Path(tempfile.mkdtemp()))
            label = f"{modname.split('.')[-1]}::{name}{[v for k, v in kw.items() if k != 'tmp_path'] or ''}"
            try:
                fn(**kw); ok += 1; print("PASS", label)
            except Exception:
                fail += 1; print("FAIL", label); traceback.print_exc(limit=3)
print(f"\n{ok} passed, {fail} failed")
