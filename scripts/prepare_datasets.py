#!/usr/bin/env python3
"""
Standardized Multi-Center Breast Ultrasound Dataset Curation & Anti-Leakage Audit.
Converts raw downloads under ./data/ into standardized 256x256 .npz + _meta.csv files
under ./data/processed/ and writes ./results/dataset_audit_summary.json.
"""

import io
import os
import json
import shutil
import zipfile
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

REPO_ROOT = Path(__file__).resolve().parents[1]
IMG_SIZE = 256


def pil_from_parquet_cell(cell) -> Image.Image:
    if isinstance(cell, Image.Image):
        return cell
    if isinstance(cell, dict):
        if cell.get("bytes") is not None:
            return Image.open(io.BytesIO(cell["bytes"]))
        if cell.get("path") is not None:
            return Image.open(cell["path"])
    if isinstance(cell, (bytes, bytearray)):
        return Image.open(io.BytesIO(cell))
    raise TypeError(f"Unsupported image cell type: {type(cell)}")


def resize_img_and_mask(img_pil: Image.Image, mask_pil: Image.Image = None):
    orig_w, orig_h = img_pil.size
    img_rgb = img_pil.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
    img_arr = np.asarray(img_rgb, dtype=np.uint8)
    if mask_pil is not None:
        m_gray = mask_pil.convert("L").resize((IMG_SIZE, IMG_SIZE), Image.Resampling.NEAREST)
        m_arr = (np.asarray(m_gray, dtype=np.uint8) > 127).astype(np.uint8)
    else:
        m_arr = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)
    return img_arr, m_arr, (orig_h, orig_w)


def compute_dhash(img_arr: np.ndarray, hash_size: int = 8) -> str:
    pil_g = Image.fromarray(img_arr).convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    px = np.asarray(pil_g, dtype=np.int16)
    diff = px[:, 1:] > px[:, :-1]
    bits = "".join("1" if b else "0" for b in diff.flatten())
    return hex(int(bits, 2))[2:].zfill(hash_size * hash_size // 4)


def process_bus_bra(base_data: Path, out_dir: Path) -> dict:
    print("Curating 1/4: BUS-BRA ...", flush=True)
    raw_dir = base_data / "raw_bus_bra"
    df_p1 = pd.read_parquet(raw_dir / "data" / "train-00000-of-00001.parquet")
    df_p2 = pd.read_parquet(raw_dir / "data" / "test-00000-of-00001.parquet")
    df_pq = pd.concat([df_p1, df_p2], ignore_index=True)

    bus_csv = pd.read_csv(raw_dir / "bus_data.csv")
    cv5_csv = pd.read_csv(raw_dir / "5-fold-cv.csv")

    pq_map = {row["filename"]: row for _, row in df_pq.iterrows()}
    assert len(pq_map) == 1875, f"Expected 1875 BUS-BRA filenames, got {len(pq_map)}"
    merged = pd.merge(bus_csv, cv5_csv.drop(columns=["Pathology"]), on="ID", how="inner")

    images, masks, records = [], [], []
    for idx, row in merged.iterrows():
        fid = row["ID"]
        pq_row = pq_map[fid]
        img_pil = pil_from_parquet_cell(pq_row["image"])
        msk_pil = pil_from_parquet_cell(pq_row["tumor_mask"])
        msk_np_raw = np.asarray(msk_pil.convert("L"), dtype=np.uint8)
        msk_pil_bin = Image.fromarray((msk_np_raw > 0).astype(np.uint8) * 255)
        img_arr, m_arr, (oh, ow) = resize_img_and_mask(img_pil, msk_pil_bin)

        images.append(img_arr)
        masks.append(m_arr)
        label_2cls = 1 if str(row["Pathology"]).strip().lower() == "malignant" else 0
        rec = {
            "idx": idx,
            "sample_id": fid,
            "patient_id": f"P_{row['Case']}",
            "pathology": str(row["Pathology"]).strip().lower(),
            "label_2cls": label_2cls,
            "label_3cls": label_2cls + 1,
            "birads": str(row["BIRADS"]),
            "scanner": str(row["Device"]).strip(),
            "histology": str(row["Histology"]).strip(),
            "side": str(row["Side"]).strip(),
            "orig_h": oh,
            "orig_w": ow,
            "lesion_area_ratio": float(m_arr.mean()),
            "test_fold": int(row["kFold"]) - 1,
        }
        for k in range(1, 6):
            val_k = (k % 5) + 1
            if int(row["kFold"]) == k:
                rec[f"split_f{k-1}"] = "test"
            elif int(row["kFold"]) == val_k:
                rec[f"split_f{k-1}"] = "val"
            else:
                rec[f"split_f{k-1}"] = "train"
        records.append(rec)

    df_meta = pd.DataFrame(records)
    for f in range(5):
        p_tr = set(df_meta[df_meta[f"split_f{f}"] == "train"]["patient_id"])
        p_va = set(df_meta[df_meta[f"split_f{f}"] == "val"]["patient_id"])
        p_te = set(df_meta[df_meta[f"split_f{f}"] == "test"]["patient_id"])
        assert not (p_tr & p_te) and not (p_va & p_te) and not (p_tr & p_va)

    np.savez_compressed(out_dir / "bus_bra.npz", images=np.stack(images), masks=np.stack(masks))
    df_meta.to_csv(out_dir / "bus_bra_meta.csv", index=False)
    return {
        "total_images": len(df_meta),
        "unique_patients": int(df_meta["patient_id"].nunique()),
        "benign": int((df_meta["label_2cls"] == 0).sum()),
        "malignant": int((df_meta["label_2cls"] == 1).sum()),
        "normal": 0,
        "birads_counts": df_meta["birads"].value_counts().to_dict(),
        "scanner_counts": df_meta["scanner"].value_counts().to_dict(),
        "zero_patient_leakage_verified": True,
    }


def process_busi(base_data: Path, out_dir: Path) -> dict:
    print("Curating 2/4: BUSI ...", flush=True)
    raw_dir = base_data / "raw_busi"
    cls_map_3 = {"normal": 0, "benign": 1, "malignant": 2}
    images, masks, records = [], [], []
    multi_mask_merged = 0
    idx = 0

    for cname in ["normal", "benign", "malignant"]:
        cdir = raw_dir / cname
        all_files = sorted(os.listdir(cdir))
        scan_files = [f for f in all_files if f.endswith(".png") and "_mask" not in f]
        for sf in scan_files:
            stem = sf[:-4]
            mask_files = [f for f in all_files if f.startswith(stem + "_mask") and f.endswith(".png")]
            if len(mask_files) > 1:
                multi_mask_merged += 1

            img_pil = Image.open(cdir / sf)
            ow, oh = img_pil.size
            merged_mask = np.zeros((oh, ow), dtype=np.uint8)
            for mf in mask_files:
                mp = Image.open(cdir / mf).convert("L").resize((ow, oh), Image.Resampling.NEAREST)
                merged_mask = np.maximum(merged_mask, (np.asarray(mp, dtype=np.uint8) > 127).astype(np.uint8))

            img_arr, m_arr, _ = resize_img_and_mask(img_pil, Image.fromarray(merged_mask * 255))
            dhash = compute_dhash(img_arr)
            images.append(img_arr)
            masks.append(m_arr)
            records.append(
                {
                    "idx": idx,
                    "sample_id": stem,
                    "pathology": cname,
                    "label_3cls": cls_map_3[cname],
                    "label_2cls": -1 if cname == "normal" else (0 if cname == "benign" else 1),
                    "dhash": dhash,
                    "num_raw_masks": len(mask_files),
                    "orig_h": oh,
                    "orig_w": ow,
                    "lesion_area_ratio": float(m_arr.mean()),
                }
            )
            idx += 1

    df_meta = pd.DataFrame(records)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    fold_assign = np.zeros(len(df_meta), dtype=int)
    for f, (_, te_idx) in enumerate(sgkf.split(df_meta, df_meta["label_3cls"], groups=df_meta["dhash"])):
        fold_assign[te_idx] = f
    df_meta["test_fold"] = fold_assign

    np.savez_compressed(out_dir / "busi.npz", images=np.stack(images), masks=np.stack(masks))
    df_meta.to_csv(out_dir / "busi_meta.csv", index=False)
    return {
        "total_images": len(df_meta),
        "unique_dhash_groups": int(df_meta["dhash"].nunique()),
        "multi_lesion_masks_merged": multi_mask_merged,
        "normal": int((df_meta["label_3cls"] == 0).sum()),
        "benign": int((df_meta["label_3cls"] == 1).sum()),
        "malignant": int((df_meta["label_3cls"] == 2).sum()),
        "zero_dhash_leakage_verified": True,
    }


def process_breast(base_data: Path, out_dir: Path) -> dict:
    print("Curating 3/4: BrEaST ...", flush=True)
    bdir = base_data / "BrEaST"
    extract_dir = bdir / "extracted"
    if not extract_dir.exists():
        with zipfile.ZipFile(bdir / "BrEaST-images-masks.zip", "r") as zf:
            zf.extractall(extract_dir)

    png_map = {}
    for root, _, files in os.walk(extract_dir):
        for fn in files:
            if fn.endswith(".png"):
                png_map[fn] = os.path.join(root, fn)

    df_xlsx = pd.read_excel(bdir / "BrEaST-clinical.xlsx", sheet_name=0)
    cls_map_3 = {"normal": 0, "benign": 1, "malignant": 2}
    images, masks, records = [], [], []

    for idx, row in df_xlsx.iterrows():
        img_fn = str(row["Image_filename"]).strip()
        img_pil = Image.open(png_map[img_fn])
        ow, oh = img_pil.size
        merged_mask = np.zeros((oh, ow), dtype=np.uint8)
        m_field = str(row.get("Mask_tumor_filename", ""))
        if m_field and m_field.lower() != "nan":
            for part in m_field.split("&"):
                mfn = part.strip()
                if mfn in png_map:
                    mp = Image.open(png_map[mfn]).convert("L").resize((ow, oh), Image.Resampling.NEAREST)
                    merged_mask = np.maximum(merged_mask, (np.asarray(mp, dtype=np.uint8) > 127).astype(np.uint8))

        img_arr, m_arr, _ = resize_img_and_mask(img_pil, Image.fromarray(merged_mask * 255))
        images.append(img_arr)
        masks.append(m_arr)
        cname = str(row["Classification"]).strip().lower()
        records.append(
            {
                "idx": idx,
                "sample_id": str(row["CaseID"]).strip(),
                "patient_id": str(row["CaseID"]).strip(),
                "pathology": cname,
                "label_3cls": cls_map_3[cname],
                "label_2cls": -1 if cname == "normal" else (0 if cname == "benign" else 1),
                "birads": str(row["BIRADS"]).strip(),
                "shape": str(row.get("Shape", "")).strip(),
                "margin": str(row.get("Margin", "")).strip(),
                "echogenicity": str(row.get("Echogenicity", "")).strip(),
                "posterior_features": str(row.get("Posterior_features", "")).strip(),
                "halo": str(row.get("Halo", "")).strip(),
                "calcifications": str(row.get("Calcifications", "")).strip(),
                "orig_h": oh,
                "orig_w": ow,
                "lesion_area_ratio": float(m_arr.mean()),
            }
        )

    df_meta = pd.DataFrame(records)
    np.savez_compressed(out_dir / "breast.npz", images=np.stack(images), masks=np.stack(masks))
    df_meta.to_csv(out_dir / "breast_meta.csv", index=False)
    return {
        "total_images": len(df_meta),
        "unique_patients": int(df_meta["patient_id"].nunique()),
        "normal": int((df_meta["label_3cls"] == 0).sum()),
        "benign": int((df_meta["label_3cls"] == 1).sum()),
        "malignant": int((df_meta["label_3cls"] == 2).sum()),
    }


def process_bus_uclm(base_data: Path, out_dir: Path) -> dict:
    print("Curating 4/4: BUS-UCLM ...", flush=True)
    df_pq = pd.read_parquet(base_data / "raw_bus_uclm" / "data" / "train-00000-of-00001.parquet")
    cls_map_3 = {"normal": 0, "benign": 1, "malignant": 2}
    images, masks, records = [], [], []

    for idx, row in df_pq.iterrows():
        img_pil = pil_from_parquet_cell(row["image"])
        msk_pil = pil_from_parquet_cell(row["mask"])
        msk_np_raw = np.asarray(msk_pil.convert("L"), dtype=np.uint8)
        img_arr, m_arr, (oh, ow) = resize_img_and_mask(img_pil, Image.fromarray((msk_np_raw > 0).astype(np.uint8) * 255))
        images.append(img_arr)
        masks.append(m_arr)
        cname = str(row["class_label"]).strip().lower()
        records.append(
            {
                "idx": idx,
                "sample_id": str(row["image_id"]),
                "patient_id": str(row["patient_id"]),
                "pathology": cname,
                "label_3cls": cls_map_3[cname],
                "label_2cls": -1 if cname == "normal" else (0 if cname == "benign" else 1),
                "orig_h": oh,
                "orig_w": ow,
                "lesion_area_ratio": float(m_arr.mean()),
            }
        )

    df_meta = pd.DataFrame(records)
    np.savez_compressed(out_dir / "bus_uclm.npz", images=np.stack(images), masks=np.stack(masks))
    df_meta.to_csv(out_dir / "bus_uclm_meta.csv", index=False)
    return {
        "total_images": len(df_meta),
        "unique_patients": int(df_meta["patient_id"].nunique()),
        "normal": int((df_meta["label_3cls"] == 0).sum()),
        "benign": int((df_meta["label_3cls"] == 1).sum()),
        "malignant": int((df_meta["label_3cls"] == 2).sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Curate and audit all 4 public BUS cohorts.")
    parser.add_argument("--data-root", default=str(REPO_ROOT / "data"))
    parser.add_argument("--ram-cache", default="", help="Optional fast RAM-disk directory (e.g. /dev/shm/pg_tza_data)")
    args = parser.parse_args()

    base_data = Path(args.data_root)
    out_dir = base_data / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "BUS-BRA": process_bus_bra(base_data, out_dir),
        "BUSI": process_busi(base_data, out_dir),
        "BrEaST": process_breast(base_data, out_dir),
        "BUS-UCLM": process_bus_uclm(base_data, out_dir),
    }
    summary["total_scans_across_4_centers"] = sum(v["total_images"] for v in summary.values())

    res_dir = REPO_ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "dataset_audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if args.ram_cache:
        shm_p = Path(args.ram_cache)
        if shm_p.exists():
            shutil.rmtree(shm_p)
        shutil.copytree(out_dir, shm_p)
        print(f"Mirrored processed datasets to RAM disk: {shm_p}")

    print("Dataset curation complete! Summary:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
