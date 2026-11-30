"""Write or verify the SHA-256 manifest of the artifact tree."""

import argparse
import hashlib
import os
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
IGNORED_DIRECTORIES = {
    ".git", ".venv", "venv", "__pycache__", ".cache", ".matplotlib",
    ".pytest_cache", ".mypy_cache", ".ruff_cache",
}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def artifact_files():
    for directory, folders, files in os.walk(ROOT):
        folders[:] = sorted(folder for folder in folders if folder not in IGNORED_DIRECTORIES)
        for folder in folders:
            if (Path(directory) / folder).is_symlink():
                raise ValueError(f"Unexpected symlink: {folder}")
        for name in sorted(files):
            if name in {"SHA256SUMS", ".DS_Store"}:
                continue
            path = Path(directory) / name
            if path.is_symlink():
                raise ValueError(f"Unexpected symlink: {path.relative_to(ROOT)}")
            yield path


def verify():
    entries = {}
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        checksum, name = line.split("  ", 1)
        if name in entries or not re.fullmatch(r"[0-9a-f]{64}", checksum):
            raise ValueError(f"Malformed or duplicate manifest entry: {name}")
        entries[name] = checksum
    actual = {path.relative_to(ROOT).as_posix(): path for path in artifact_files()}
    if entries.keys() != actual.keys():
        raise ValueError(
            f"Manifest inventory mismatch. Missing: {sorted(entries.keys() - actual.keys())}. "
            f"Unlisted: {sorted(actual.keys() - entries.keys())}."
        )
    for name, path in actual.items():
        if sha256(path) != entries[name]:
            raise ValueError(f"SHA-256 mismatch: {name}")
    return len(actual)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Replace SHA256SUMS with the current inventory")
    if parser.parse_args().write:
        entries = sorted((path.relative_to(ROOT).as_posix(), sha256(path)) for path in artifact_files())
        (ROOT / "SHA256SUMS").write_text("".join(f"{digest}  {name}\n" for name, digest in entries))
    print(f"SHA-256 verified for {verify()} files")


if __name__ == "__main__":
    main()
