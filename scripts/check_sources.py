"""Compile Python sources and check shell syntax without touching artifacts."""
import argparse
import py_compile
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXCLUDED = {".git", "__pycache__", "build", "cache", "deps", "mounts", "results"}


def source_paths():
    if (ROOT / ".git").exists():
        names = subprocess.check_output(
            ["git", "-C", str(ROOT), "ls-files", "-z", "--cached", "--others", "--exclude-standard"]
        )
        return sorted({ROOT / name for name in names.decode().split("\0")
                       if name and (ROOT / name).is_file()})
    return sorted(path for path in ROOT.rglob("*") if path.is_file()
                  and not EXCLUDED.intersection(path.relative_to(ROOT).parts))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--python-only", action="store_true")
    args = parser.parse_args()
    paths = source_paths()
    python = [path for path in paths if path.suffix == ".py"]
    scripts = [path for path in paths if path.suffix == ".sh"]
    with tempfile.TemporaryDirectory() as directory:
        for index,path in enumerate(python):
            py_compile.compile(str(path), cfile=str(Path(directory) / f"{index}.pyc"), doraise=True)
    print(f"PASS py_compile for {len(python)} Python files")
    if not args.python_only:
        for path in scripts:
            subprocess.run(["bash", "-n", str(path)], check=True)
        print(f"PASS bash -n for {len(scripts)} shell files")


if __name__ == "__main__":
    main()
