"""Fetch the pinned Linux CUDA wheels, retaining progress across restarts."""

import hashlib
from html.parser import HTMLParser
from pathlib import Path
from time import sleep
from urllib.error import HTTPError
from urllib.parse import unquote, urljoin, urlsplit
from urllib.request import Request, urlopen


INDEX = "https://download.pytorch.org/whl/cu126/"
WHEELS = {
    "torch": "2.6.0+cu126",
    "torchvision": "0.21.0+cu126",
    "triton": "3.2.0",
    "nvidia-cuda-nvrtc-cu12": "12.6.77",
    "nvidia-cuda-runtime-cu12": "12.6.77",
    "nvidia-cuda-cupti-cu12": "12.6.80",
    "nvidia-cudnn-cu12": "9.5.1.17",
    "nvidia-cublas-cu12": "12.6.4.1",
    "nvidia-cufft-cu12": "11.3.0.4",
    "nvidia-curand-cu12": "10.3.7.77",
    "nvidia-cusolver-cu12": "11.7.1.2",
    "nvidia-cusparse-cu12": "12.5.4.2",
    "nvidia-cusparselt-cu12": "0.6.3",
    "nvidia-nccl-cu12": "2.21.5",
    "nvidia-nvtx-cu12": "12.6.77",
    "nvidia-nvjitlink-cu12": "12.6.85",
}


class WheelIndex(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        link = dict(attrs).get("href")
        if tag == "a" and link:
            self.links.append(link)


def wheel_link(package, version):
    page = urljoin(INDEX, package + "/")
    index = WheelIndex()
    with urlopen(page, timeout=30) as response:
        index.feed(response.read().decode())
    prefix = f"{package.replace('-', '_')}-{version}-"
    for link in index.links:
        url = urljoin(page, link)
        parts = urlsplit(url)
        name = unquote(parts.path.rsplit("/", 1)[-1])
        if parts.scheme != "https" or not name.startswith(prefix) or not name.endswith(".whl"):
            continue
        tags = name[len(prefix):-4].split("-")
        if len(tags) == 3 and tags[0] in {"cp310", "py3"} and "linux" in tags[2] and "x86_64" in tags[2]:
            algorithm, _, checksum = parts.fragment.partition("=")
            if algorithm != "sha256" or len(checksum) != 64:
                raise ValueError(f"No SHA-256 in PyTorch index for {name}")
            return url.split("#", 1)[0], name, checksum
    raise ValueError(f"No Linux CPython 3.10 wheel for {package}=={version}")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch_wheel(directory, item):
    url, name, checksum = wheel_link(*item)
    final = directory / name
    if final.is_file() and sha256(final) == checksum:
        print(f"Verified existing {name}", flush=True)
        return
    partial = final.with_suffix(".whl.part")
    for attempt in range(3):
        try:
            if partial.is_file() and sha256(partial) == checksum:
                partial.replace(final)
                break
            offset = partial.stat().st_size if partial.exists() else 0
            headers = {"Range": f"bytes={offset}-"} if offset else {}
            with urlopen(Request(url, headers=headers), timeout=30) as response:
                if response.status == 206:
                    expected_prefix = f"bytes {offset}-"
                    content_range = response.headers.get("Content-Range", "")
                    if not content_range.startswith(expected_prefix):
                        raise ValueError(f"Unexpected byte range for {name}")
                    mode = "ab"
                    total_bytes = content_range.rpartition("/")[2]
                else:
                    mode = "wb"
                    total_bytes = response.headers.get("Content-Length", "")
                with partial.open(mode) as output:
                    for block in iter(lambda: response.read(4 * 1024 * 1024), b""):
                        output.write(block)
            if total_bytes.isdecimal() and partial.stat().st_size != int(total_bytes):
                raise OSError(f"Transfer ended early for {name}")
            if sha256(partial) != checksum:
                partial.unlink()
                raise OSError(f"Checksum mismatch for {name}")
            partial.replace(final)
            break
        except OSError as error:
            if attempt == 2 or not directory.is_dir():
                raise
            if isinstance(error, HTTPError) and error.code == 416:
                # A complete partial already failed the checksum check above.
                partial.unlink(missing_ok=True)
            sleep(attempt + 1)
    print(f"Saved {name}", flush=True)


def main():
    directory = Path(__file__).resolve().parents[1] / ".runtime" / "downloads" / "cuda-wheels"
    directory.mkdir(parents=True, exist_ok=True)
    for item in WHEELS.items():
        fetch_wheel(directory, item)


if __name__ == "__main__":
    main()
