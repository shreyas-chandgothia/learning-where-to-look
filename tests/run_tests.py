"""Run all tests without pytest:  python tests/run_tests.py   (pytest also works:  pytest tests)."""
import importlib.util
import pathlib
import sys
import traceback
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

failed = skipped = 0
for path in sorted((ROOT / "tests").glob("test_*.py")):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for name in sorted(n for n in dir(mod) if n.startswith("test_")):
        try:
            getattr(mod, name)()
            print(f"PASS {path.stem}.{name}")
        except unittest.SkipTest as e:
            skipped += 1
            print(f"SKIP {path.stem}.{name}: {e}")
        except Exception:
            failed += 1
            print(f"FAIL {path.stem}.{name}")
            traceback.print_exc()
print(("all tests passed" if not failed else f"{failed} test(s) failed") + (f" ({skipped} skipped)" if skipped else ""))
sys.exit(1 if failed else 0)
