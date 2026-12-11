"""Script for downloading Middlebury dataset and decoding .pfm file 
structure. File is based on scripts from ziizouz on github.
https://github.com/ziizouz/middlebury-stereo-dataset"""

import shutil
import urllib.request
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin

import cv2
import numpy as np

ZIP_INDEX_URL = "https://vision.middlebury.edu/stereo/data/scenes2014/zip/"
PERFECT_ONLY = True
DATA_DIR = Path("dataset")
MAX_RETRIES = 3
USER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"

# Disparity PNGs are 16-bit with value = disparity_in_pixels * DISP_SCALE.
# 64 gives 1/64 px precision and a max representable disparity of ~1023 px.
# To recover pixels:  disp = cv2.imread(path, cv2.IMREAD_UNCHANGED) / DISP_SCALE
DISP_SCALE = 64.0


def download(url: str, dest: Path) -> None:
    """Download url to dest, retrying a few times."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req) as resp, open(dest, "wb") as out:
                shutil.copyfileobj(resp, out)
            return
        except Exception as e:
            dest.unlink(missing_ok=True)
            print(f"  attempt {attempt}/{MAX_RETRIES} failed: {e}")
    raise RuntimeError(f"Could not download {url}")


class _LinkParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.hrefs = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            for k, v in attrs:
                if k == "href" and v:
                    self.hrefs.append(v)


def list_zip_urls(index_url: str) -> list:
    """Scrape the server's directory listing for every .zip link."""
    req = urllib.request.Request(index_url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req) as resp:
        html = resp.read().decode("utf-8", errors="replace")
    parser = _LinkParser()
    parser.feed(html)
    urls = sorted({urljoin(index_url, h) for h in parser.hrefs
                   if h.lower().endswith(".zip")})
    if PERFECT_ONLY:
        urls = [u for u in urls if u.endswith("-perfect.zip")]
    return urls


def read_pfm(path: Path) -> np.ndarray:
    """Read a PFM file directly into a float32 array."""
    with open(path, "rb") as f:
        header = f.readline().decode().strip()
        if header not in ("PF", "Pf"):
            raise ValueError(f"{path} is not a PFM file")
        channels = 3 if header == "PF" else 1
        w, h = map(int, f.readline().decode().split())
        scale = float(f.readline().decode().strip())
        endian = "<" if scale < 0 else ">"
        data = np.fromfile(f, dtype=endian + "f4")
    shape = (h, w, channels) if channels == 3 else (h, w)
    return np.flipud(data.reshape(shape))  # PFM rows are stored bottom-to-top


def save_disparity_png(disp: np.ndarray, out_path: Path, valid_path: Path) -> None:
    """Save disparity (pixels) as a 16-bit PNG plus an 8-bit validity mask.

    Invalid pixels (inf/NaN in the PFM) are written as 0 in the disparity PNG
    and 0 in the mask; valid pixels are 255 in the mask.
    """
    valid = np.isfinite(disp) & (disp > 0)
    scaled = np.where(valid, disp * DISP_SCALE, 0.0)
    if scaled.max() > 65535:
        print(f"  warning: {out_path.parent.name} exceeds 16-bit range, clipping")
    scaled = np.clip(np.round(scaled), 0, 65535).astype(np.uint16)
    cv2.imwrite(str(out_path), scaled)
    cv2.imwrite(str(valid_path), (valid * 255).astype(np.uint8))


def main() -> None:
    DATA_DIR.mkdir(exist_ok=True)

    # 1. Download (skipped for scenes that are already extracted)
    urls = list_zip_urls(ZIP_INDEX_URL)
    if not urls:
        raise SystemExit(f"No zip links found at {ZIP_INDEX_URL}")
    print(f"Found {len(urls)} zip files")
    for url in urls:
        name = url.rstrip("/").split("/")[-1]
        dest = DATA_DIR / name
        scene_dir = DATA_DIR / name.removesuffix(".zip")
        if dest.exists() or scene_dir.exists():
            print(f"Already downloaded: {name}")
            continue
        print(f"Downloading {url}")
        download(url, dest)

    # 2. Unzip (and remove zips to save space)
    for zip_path in DATA_DIR.glob("*.zip"):
        print(f"Unzipping {zip_path.name}")
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(DATA_DIR)
        zip_path.unlink()

    # 3. Convert disp0.pfm / disp1.pfm to PNGs inside each scene folder
    print("Writing disparity PNGs ...")
    count = 0
    for folder in sorted(DATA_DIR.glob("*-perfect")):
        for i in (0, 1):
            pfm = folder / f"disp{i}.pfm"
            if not pfm.exists():
                print(f"  skipping {folder.name} view {i} (missing file)")
                continue
            save_disparity_png(
                read_pfm(pfm),
                out_path=folder / f"disp{i}.png",
                valid_path=folder / f"disp{i}_valid.png",
            )
            count += 1
    print(f"Done: {count} disparity maps saved (scale = {DISP_SCALE:g}).")


if __name__ == "__main__":
    main()
