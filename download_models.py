"""Download the V1-optimized release using Python 3.11 or newer."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen
from zipfile import ZipFile


BASE = "https://github.com/n0ts0lazy/sign-to-speech-with-temporal-correction/releases/download/v1.0-optimized/"
ROOT = Path(__file__).resolve().parent
DIGESTS = {
    "paper": "f961f565267fb892ed4b375ef346ace375f249027f810aae6fea4c7365b7a5ee",
    "optimized": "da4786428a8932483e2c6e7ba34db3bfda8f523247a3abe6100c7ac9bdfd8fed",
}


def install(version):
    folder = version + "_version"
    dest = ROOT / "models" / folder
    dest.parent.mkdir(exist_ok=True)
    archive = dest.parent / (folder + ".zip.part")
    offset = archive.stat().st_size if archive.exists() else 0
    if offset >= {"paper": 385471691, "optimized": 385459283}[version]:
        offset = 0
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    with urlopen(Request(BASE + folder + ".zip", headers=headers), timeout=90) as response:
        if response.status != 206:
            offset = 0
        elif not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
            raise ValueError("Unexpected download range")
        with archive.open("ab" if offset else "wb") as stream:
            size = offset
            while chunk := response.read(1024 * 1024):
                stream.write(chunk)
                size += len(chunk)
                if size // 33554432 != (size - len(chunk)) // 33554432:
                    print(f"{version} downloaded {size // 1048576} MiB", flush=True)
    with archive.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != DIGESTS[version]:
        archive.unlink()
        raise ValueError(f"Checksum mismatch for {version}")
    names = ("resnet.pt", "mvit.pt", "dual.onnx")
    with TemporaryDirectory(dir=dest.parent) as tmp, ZipFile(archive) as bundle:
        for name in names:
            with bundle.open(f"models/{folder}/{name}") as src, (Path(tmp) / name).open("wb") as dst:
                shutil.copyfileobj(src, dst)
        dest.mkdir(exist_ok=True)
        for name in names:
            (Path(tmp) / name).replace(dest / name)
    archive.unlink()
    print(f"Verified and installed {version} models in {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=[*DIGESTS, "both"], default="both")
    version = parser.parse_args().version
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(install, DIGESTS if version == "both" else [version]))
