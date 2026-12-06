"""Show what is inside a folder, to set the config paths. Usage: python scripts/inspect_dataset.py "D:/data/ISIC2019" [--depth 3]"""
import argparse
from collections import Counter
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--depth", type=int, default=3)
    a = ap.parse_args()
    root = Path(a.path).expanduser()
    if not root.is_dir():
        raise SystemExit(f"Not a folder: {root}")

    def walk(d: Path, level: int):
        files = [p for p in d.iterdir() if p.is_file()]
        ext = Counter(p.suffix.lower() or "(none)" for p in files)
        pad = "  " * level
        print(f"{pad}{d.name}/   files: {len(files)} {dict(ext) if ext else ''}")
        for p in sorted(files)[:3]:
            print(f"{pad}    e.g. {p.name}")
        if level < a.depth:
            for sd in sorted(p for p in d.iterdir() if p.is_dir()):
                walk(sd, level + 1)

    walk(root, 0)


if __name__ == "__main__":
    main()
