"""Fetch the UCI dataset: ``python -m gridhybrid.download [--force]``.

Standard library only. The zip is read in memory, only the expected CSV member is taken
(nothing else is extracted), its SHA-256 is checked, and the file is written atomically.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import os
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from gridhybrid.config import Config, load_config
from gridhybrid.data import sha256_file


def _fetch(url: str, timeout: float, max_bytes: int) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310 (URL comes from the config)
        blob = resp.read(max_bytes + 1)
    if len(blob) > max_bytes:
        raise ValueError(f"download from {url} is larger than {max_bytes} bytes")
    return blob


def _extract_member(blob: bytes, member: str, max_bytes: int) -> bytes:
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        try:
            info = zf.getinfo(member)
        except KeyError:
            raise ValueError(f"{member!r} is not in the downloaded zip (found: {zf.namelist()})") from None
        if info.file_size > max_bytes:
            raise ValueError(f"{member!r} is larger than {max_bytes} bytes")
        return zf.read(info)


def download_dataset(cfg: Config, force: bool = False) -> Path:
    """Place the raw CSV at ``cfg.paths.raw_csv`` and return that path.

    A file that already has the expected checksum is kept (unless ``force``). A download
    with a wrong checksum raises ``ValueError`` and writes nothing, so an existing file is
    never replaced by bad data.
    """
    dl, target = cfg.download, cfg.paths.raw_csv
    if not force and target.is_file() and sha256_file(target) == dl.sha256:
        return target
    content = _extract_member(_fetch(dl.url, dl.timeout_s, dl.max_bytes), dl.member, dl.max_bytes)
    digest = hashlib.sha256(content).hexdigest()
    if digest != dl.sha256:
        raise ValueError(f"checksum mismatch for {dl.member}: expected {dl.sha256}, got {digest}")
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".part")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(content)
        os.replace(tmp, target)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return target


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None, help="YAML settings (default: configs/default.yaml)")
    parser.add_argument("--force", action="store_true", help="download again even if the file is valid")
    args = parser.parse_args(argv)
    path = download_dataset(load_config(args.config), force=args.force)
    print(f"dataset ready: {path}")


if __name__ == "__main__":
    main()
