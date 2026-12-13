import sys, pathlib, shutil
sys.path.insert(0, "tests/replay"); sys.path.insert(0, "tests")
import importlib.util
spec = importlib.util.spec_from_file_location("trf", "tests/replay/test_reference_family.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
out = pathlib.Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
fam = m._family(out)
rec = fam.stage("source")
print(sorted(rec))
