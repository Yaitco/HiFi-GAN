"""Fetch a public Yandex Disk ZIP and print its validated dataset root."""

import argparse
import hashlib
import shutil
import stat
from pathlib import Path, PurePosixPath, PureWindowsPath
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import requests

DEFAULT_URL = "https://disk.360.yandex.ru/d/Mzh9T9OEZKSsww"
API = "https://cloud-api.yandex.net/v1/disk/public/resources"


def unpack(archive, destination):
    with ZipFile(archive) as z:
        for entry in z.infolist():
            name = PurePosixPath(entry.filename)
            if (
                name.is_absolute()
                or ".." in name.parts
                or "\\" in entry.filename
                or PureWindowsPath(entry.filename).drive
                or stat.S_ISLNK(entry.external_attr >> 16)
            ):
                raise ValueError(f"Unsafe ZIP entry: {entry.filename!r}")
            path = destination / name
            if entry.is_dir():
                path.mkdir(parents=True, exist_ok=True)
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                with z.open(entry) as src, path.open("xb") as dst:
                    # Reading the member to EOF verifies its CRC.
                    shutil.copyfileobj(src, dst)


def dataset_root(directory):
    matches = [
        p.parent
        for p in directory.rglob("transcriptions")
        if "__MACOSX" not in p.parts
        and p.is_dir()
        and any(f.is_file() for f in p.glob("*.txt"))
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one transcriptions/ containing TXT files, found {len(matches)}"
        )
    return matches[0]


def fetch(url, out):
    params = {"public_key": url}
    meta = requests.get(API, params={**params, "fields": "type,sha256"}, timeout=30)
    meta.raise_for_status()
    item = meta.json()
    if item.get("type") != "file":
        raise ValueError("Provide a Yandex Disk public file link to a ZIP")
    digest = item["sha256"]
    if len(bytes.fromhex(digest)) != 32:
        raise ValueError("Invalid SHA-256 from Yandex Disk")
    out.mkdir(parents=True, exist_ok=True)
    target = out.resolve() / digest
    if target.is_dir():
        return dataset_root(target)
    link = requests.get(f"{API}/download", params=params, timeout=30)
    link.raise_for_status()
    with TemporaryDirectory(dir=out) as tmp:
        archive = Path(tmp) / "download.zip"
        with requests.get(
            link.json()["href"], stream=True, timeout=(15, 120)
        ) as response:
            response.raise_for_status()
            with archive.open("wb") as file:
                for chunk in response.iter_content(2**20):
                    file.write(chunk)
        with archive.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != digest:
                raise ValueError("Downloaded ZIP failed the published SHA-256 check")
        staging = Path(tmp) / "unpacked"
        staging.mkdir()
        unpack(archive, staging)
        root = dataset_root(staging)
        relative = root.relative_to(staging)
        try:
            staging.rename(target)
        except OSError:
            if not target.is_dir():
                raise
            return dataset_root(target)
        return target / relative


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--output-dir", type=Path, default=Path("data/custom"))
    args = parser.parse_args()
    print(fetch(args.url, args.output_dir))
