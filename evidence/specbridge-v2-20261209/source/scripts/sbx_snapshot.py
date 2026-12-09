"""Publish atomic, stable numerical snapshots while live lanes keep running."""

import argparse
import os
from pathlib import Path
import tarfile


def publish(root, tag, relative):
    root = Path(root).resolve()
    if tag not in ("P0", "P1", "F1", "F2", "F3", "F4", "matched-F1", "matched-F2", "matched-F3", "matched-F4"):
        raise ValueError("Unexpected snapshot tag")
    paths = [root / path for path in relative]
    if any(root not in p.resolve().parents or not p.exists() or p.is_symlink() for p in paths):
        raise ValueError("Missing or out-of-scope snapshot evidence")
    dst = root / "snapshots"
    dst.mkdir(exist_ok=True)
    final = dst / (tag + ".tar.gz")
    if final.exists():
        return
    pending = dst / (tag + ".pending")
    with tarfile.open(pending, "w:gz", compresslevel=3) as archive:
        for path in paths:
            def include(info):
                member = Path(info.name)
                if member.suffix in {".pt", ".pth", ".ckpt", ".pending", ".lock"}:
                    return None
                if not (info.isfile() or info.isdir()):
                    raise ValueError(f"Unexpected snapshot entry: {info.name}")
                return info
            archive.add(path, arcname=path.relative_to(root).as_posix(), filter=include)
    os.replace(pending, final)
    print(f"SNAPSHOT={tag}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("tag")
    parser.add_argument("paths", nargs="+")
    args = parser.parse_args()
    publish(args.root, args.tag, args.paths)


if __name__ == "__main__":
    main()
