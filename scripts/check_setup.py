"""Environment check:  python scripts/check_setup.py"""
import importlib
import sys

ok = True
for mod in ("numpy", "pandas", "PIL", "yaml", "matplotlib", "tqdm", "scipy", "sklearn", "pytest"):
    try:
        m = importlib.import_module(mod)
        print(f"OK       {mod} {getattr(m, '__version__', '')}")
    except ImportError:
        print(f"MISSING  {mod}   -> pip install -r requirements.txt")
        ok = False
for mod in ("torch", "torchvision"):
    try:
        m = importlib.import_module(mod)
        extra = f"  (CUDA GPU available: {m.cuda.is_available()})" if mod == "torch" else ""
        print(f"OK       {mod} {m.__version__}{extra}")
    except ImportError:
        print(f"MISSING  {mod}   -> see README.md step 3")
        ok = False
print("Python", sys.version.split()[0])
sys.exit(0 if ok else 1)
