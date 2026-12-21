"""Dataset download: local file:// zips only, no network."""

import dataclasses
import hashlib
import urllib.error
import zipfile

import pytest

from gridhybrid import data
from gridhybrid.config import load_config
from gridhybrid.download import download_dataset

CONTENT = b"a,b\n1,2\n3,4\n"
MEMBER = "Data_for_UCI_named.csv"


def _make_cfg(tmp_path, members, sha256=None):
    """Config whose URL is a local zip holding ``members`` and whose target is inside tmp_path."""
    zpath = tmp_path / "src.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        for name, blob in members.items():
            zf.writestr(name, blob)
    base = load_config()
    dl = dataclasses.replace(base.download, url=zpath.as_uri(), member=MEMBER,
                             sha256=sha256 or hashlib.sha256(CONTENT).hexdigest())
    paths = dataclasses.replace(base.paths, raw_csv=tmp_path / "raw" / MEMBER)
    return dataclasses.replace(base, download=dl, paths=paths)


def test_downloads_and_extracts_only_the_expected_member(tmp_path):
    cfg = _make_cfg(tmp_path, {MEMBER: CONTENT, "other.txt": b"junk"})
    path = download_dataset(cfg)
    assert path == cfg.paths.raw_csv and path.read_bytes() == CONTENT
    assert sorted(p.name for p in path.parent.iterdir()) == [MEMBER]


def test_valid_existing_file_is_kept_and_force_replaces_it(tmp_path):
    cfg = _make_cfg(tmp_path, {MEMBER: CONTENT})
    download_dataset(cfg)
    zpath = tmp_path / "src.zip"
    zpath.unlink()                                  # a second fetch would now fail
    assert download_dataset(cfg).read_bytes() == CONTENT
    with pytest.raises(urllib.error.URLError):
        download_dataset(cfg, force=True)
    assert cfg.paths.raw_csv.read_bytes() == CONTENT


def test_wrong_checksum_raises_and_leaves_no_file(tmp_path):
    cfg = _make_cfg(tmp_path, {MEMBER: b"tampered"}, sha256=hashlib.sha256(CONTENT).hexdigest())
    with pytest.raises(ValueError, match="checksum mismatch"):
        download_dataset(cfg)
    assert not cfg.paths.raw_csv.exists()
    assert not list(cfg.paths.raw_csv.parent.glob("*"))


def test_invalid_existing_file_is_replaced_by_a_good_download(tmp_path):
    cfg = _make_cfg(tmp_path, {MEMBER: CONTENT})
    cfg.paths.raw_csv.parent.mkdir(parents=True)
    cfg.paths.raw_csv.write_bytes(b"corrupt")
    assert download_dataset(cfg).read_bytes() == CONTENT


def test_missing_member_raises(tmp_path):
    cfg = _make_cfg(tmp_path, {"wrong.csv": CONTENT})
    with pytest.raises(ValueError, match="not in the downloaded zip"):
        download_dataset(cfg)
    assert not cfg.paths.raw_csv.exists()


def test_oversized_member_is_refused(tmp_path):
    cfg = _make_cfg(tmp_path, {MEMBER: CONTENT})
    small = dataclasses.replace(cfg.download, max_bytes=5)
    with pytest.raises(ValueError, match="larger than"):
        download_dataset(dataclasses.replace(cfg, download=small))


def test_missing_raw_csv_error_names_the_download_command(tmp_path):
    cfg = load_config()
    with pytest.raises(FileNotFoundError, match="python -m gridhybrid.download"):
        data.load_raw(tmp_path / "nope.csv", cfg)


def test_configured_checksum_is_the_published_one():
    cfg = load_config()
    assert cfg.download.sha256 == "7afc3154fed9cd65258b3403b60381fe6b0d832bf817a1ea4866395d05a84a83"
    assert cfg.download.url.startswith("https://archive.ics.uci.edu/")
