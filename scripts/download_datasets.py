#!/usr/bin/env python3
"""
Automated Open-Access Downloader for All Four Public Breast Ultrasound Cohorts:
1. BUS-BRA (Gómez-Flores et al., Med. Phys. 2024): 1,875 scans + official Zenodo CSV partitions
2. BUSI (Al-Dhabyani et al., Data in Brief 2020): 780 scans (Normal, Benign, Malignant) + masks
3. BrEaST (Pawłowska et al., Sci. Data 2024, TCIA): 256 scans + masks + 21-column BI-RADS table
4. BUS-UCLM (Vallez et al., Sci. Data 2025): 683 scans + expert masks
"""

import os
import ssl
import zlib
import struct
import argparse
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def fetch_url_bytes(url: str, headers: dict = None, timeout: int = 180) -> bytes:
    ctx = ssl._create_unverified_context()
    req = urllib.request.Request(url, headers=headers or {"User-Agent": "Python-PGTZA-Downloader/1.0"})
    with urllib.request.urlopen(req, context=ctx, timeout=timeout) as r:
        return r.read()


def download_busbra_official_csvs(dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    if (dst_dir / "5-fold-cv.csv").exists() and (dst_dir / "bus_data.csv").exists():
        print("[SKIP] BUS-BRA official CSV partitions already present.")
        return

    print("Fetching official BUS-BRA metadata & 5-fold CSVs from Zenodo record 8231412 ...")
    buf = fetch_url_bytes(
        "https://zenodo.org/api/records/8231412/files/BUSBRA.zip/content",
        headers={"Range": "bytes=0-49631", "User-Agent": "curl/8.4.0"},
    )
    pos = 0
    while pos + 30 <= len(buf) and buf[pos : pos + 4] == b"PK\x03\x04":
        _, _, method, _, _, _, csize, _, fnlen, exlen = struct.unpack("<HHHHHIIIHH", buf[pos + 4 : pos + 30])
        fname = buf[pos + 30 : pos + 30 + fnlen].decode("utf-8")
        d_start = pos + 30 + fnlen + exlen
        d_end = d_start + csize
        if d_end <= len(buf) and fname.endswith(".csv"):
            raw = zlib.decompress(buf[d_start:d_end], -15) if method == 8 else buf[d_start:d_end]
            out_f = dst_dir / os.path.basename(fname)
            out_f.write_bytes(raw)
            print(f"  Extracted {out_f.name} ({len(raw)} bytes)")
        pos = d_end


def download_tcia_breast(dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "Mozilla/5.0"}
    files = [
        (
            "https://www.cancerimagingarchive.net/wp-content/uploads/BrEaST-Lesions-USG-clinical-data-Dec-15-2023.xlsx",
            "BrEaST-clinical.xlsx",
        ),
        (
            "https://www.cancerimagingarchive.net/wp-content/uploads/BrEaST-Lesions_USG-images_and_masks-Dec-15-2023.zip",
            "BrEaST-images-masks.zip",
        ),
    ]
    for url, fn in files:
        out_p = dst_dir / fn
        if out_p.exists() and out_p.stat().st_size > 1000:
            print(f"[SKIP] {fn} already downloaded.")
            continue
        print(f"Downloading TCIA BrEaST {fn} ...")
        data = fetch_url_bytes(url, headers=headers, timeout=300)
        out_p.write_bytes(data)
        print(f"  Saved {fn} ({len(data) / 1e6:.2f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download all 4 public breast ultrasound datasets.")
    parser.add_argument("--data-root", default=str(REPO_ROOT / "data"))
    parser.add_argument("--hf-endpoint", default=os.environ.get("HF_ENDPOINT", "https://huggingface.co"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    os.environ["HF_ENDPOINT"] = args.hf_endpoint
    from huggingface_hub import snapshot_download, hf_hub_download

    root = Path(args.data_root)
    root.mkdir(parents=True, exist_ok=True)

    # 1. BUS-BRA (Parquet images/masks + official Zenodo CSV splits)
    print("\n[1/4] Downloading BUS-BRA ...")
    snapshot_download(
        repo_id="UltraBench/BUS-BRA",
        repo_type="dataset",
        local_dir=str(root / "raw_bus_bra"),
        max_workers=args.workers,
    )
    download_busbra_official_csvs(root / "raw_bus_bra")

    # 2. BUSI
    print("\n[2/4] Downloading BUSI ...")
    snapshot_download(
        repo_id="theshoaibme/panorgan-busi-breast-ultrasound",
        repo_type="dataset",
        local_dir=str(root / "raw_busi"),
        max_workers=min(args.workers, 2),
    )

    # 3. BrEaST (TCIA direct open-access archive)
    print("\n[3/4] Downloading BrEaST (TCIA) ...")
    download_tcia_breast(root / "BrEaST")

    # 4. BUS-UCLM
    print("\n[4/4] Downloading BUS-UCLM ...")
    (root / "raw_bus_uclm").mkdir(parents=True, exist_ok=True)
    hf_hub_download(
        repo_id="MedOtter/BUS-UCLM",
        filename="data/train-00000-of-00001.parquet",
        repo_type="dataset",
        local_dir=str(root / "raw_bus_uclm"),
    )

    print(f"\nAll 4 public cohorts downloaded successfully under: {root}")


if __name__ == "__main__":
    main()
