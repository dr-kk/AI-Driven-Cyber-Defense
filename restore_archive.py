"""Reconstruct and verify the original revision archive from committed binary parts."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import zipfile

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "artifacts" / "archive_parts" / "manifest.json"
NAME = "TDSC_Revision_V2_20261218_1023.zip"

def digest(path):
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / NAME)
    parser.add_argument("--extract", type=Path, help="Optional extraction directory (normalizes Windows ZIP paths).")
    args = parser.parse_args()
    spec = json.loads(MANIFEST.read_text(encoding="utf-8"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_name(args.output.name + ".tmp")
    try:
        with tmp.open("wb") as dst:
            for index, part in enumerate(spec["parts"]):
                src = MANIFEST.parent / part["file"]
                if part["index"] != index or src.stat().st_size != part["bytes"] or digest(src) != part["sha256"]:
                    raise ValueError(f"Archive part {index} failed verification: {src}")
                with src.open("rb") as fh:
                    shutil.copyfileobj(fh, dst)
        if tmp.stat().st_size != spec["bytes"] or digest(tmp) != spec["sha256"]:
            raise ValueError("Reconstructed archive failed SHA-256 or length verification")
        with zipfile.ZipFile(tmp) as z:
            bad = z.testzip()
            if bad is not None:
                raise ValueError(f"Archive CRC check failed: {bad}")
        tmp.replace(args.output)
    finally:
        if tmp.exists():
            tmp.unlink()
    print(f"Verified archive: {args.output}\nSHA-256: {spec['sha256']}")
    if args.extract:
        dest = args.extract.resolve()
        dest.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(args.output) as z:
            for info in z.infolist():
                path = PurePosixPath(info.filename.replace("\\", "/"))
                if path.is_absolute() or ".." in path.parts or (path.parts and ":" in path.parts[0]):
                    raise ValueError(f"Unsafe member: {info.filename}")
                target = dest.joinpath(*path.parts).resolve()
                if not target.is_relative_to(dest):
                    raise ValueError(f"Unsafe target: {target}")
                if info.is_dir() or info.filename.replace("\\", "/").endswith("/"):
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(info) as src, target.open("wb") as out:
                        shutil.copyfileobj(src, out)
        print(f"Extracted to: {dest}")

if __name__ == "__main__":
    main()
