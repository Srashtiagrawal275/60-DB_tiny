"""Minimal test runner for the venv whose pytest install is broken (INTERNALERROR in _pytest.nodeid).
Runs every test_* function of the given modules; expands @pytest.mark.parametrize; tmp_path -> temp dir."""
import importlib, inspect, sys, tempfile, traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ok = fail = 0
for mod_name in sys.argv[1:]:
    mod = importlib.import_module(mod_name)
    for name, fn in inspect.getmembers(mod, inspect.isfunction):
        if not name.startswith("test_") or fn.__module__ != mod.__name__: continue
        marks = getattr(fn, "pytestmark", [])
        cases = [{}]
        for mk in marks:
            if mk.name == "parametrize":
                argn, vals = mk.args[0], mk.args[1]
                names = [a.strip() for a in argn.split(",")]
                cases = [{**c, **dict(zip(names, v if len(names) > 1 else (v,)))} for c in cases for v in vals]
        for c in cases:
            kw = dict(c)
            if "tmp_path" in inspect.signature(fn).parameters: kw["tmp_path"] = Path(tempfile.mkdtemp())
            try: fn(**kw); ok += 1; print("PASS", mod_name, name, c or "")
            except Exception: fail += 1; print("FAIL", mod_name, name, c or ""); traceback.print_exc()
print(f"\n{ok} passed, {fail} failed"); sys.exit(1 if fail else 0)
