import os
import glob
import argparse
import numpy as np
import pandas as pd
import SimpleITK as sitk
from pathlib import Path
from tqdm import tqdm


def load_itk_image(mhd_path: str):
    """Load a .mhd/.raw CT scan and return the SimpleITK image."""
    return sitk.ReadImage(str(mhd_path))


def resample_image(itk_image: sitk.Image, new_spacing=(1.0, 1.0, 1.0)) -> sitk.Image:
    """Resample 3D CT scan to isotropic spacing (default 1x1x1 mm)."""
    original_spacing = itk_image.GetSpacing()
    original_size = itk_image.GetSize()

    new_size = [
        int(round(osz * ospc / nspc))
        for osz, ospc, nspc in zip(original_size, original_spacing, new_spacing)
    ]

    resample = sitk.ResampleImageFilter()
    resample.SetOutputSpacing(new_spacing)
    resample.SetSize(new_size)
    resample.SetOutputDirection(itk_image.GetDirection())
    resample.SetOutputOrigin(itk_image.GetOrigin())
    resample.SetTransform(sitk.Transform())
    resample.SetDefaultPixelValue(-1000)  # Air in Hounsfield Units
    resample.SetInterpolator(sitk.sitkLinear)

    return resample.Execute(itk_image)


def normalize_hu(volume: np.ndarray, min_hu: float = -1000.0, max_hu: float = 400.0) -> np.ndarray:
    """Clip to lung window [-1000, 400] HU and scale to [0.0, 1.0]."""
    volume = np.clip(volume, min_hu, max_hu)
    volume = (volume - min_hu) / (max_hu - min_hu)
    return volume.astype(np.float32)


def extract_patch(volume: np.ndarray, center_zyx: tuple, patch_size=(32, 64, 64)) -> np.ndarray:
    """Extract a 3D patch centered at (z, y, x) with zero-padding at boundaries."""
    pz, py, px = patch_size
    cz, cy, cx = center_zyx
    dz, dy, dx = pz // 2, py // 2, px // 2

    # Pad volume to safely handle nodules near lung boundaries
    padded = np.pad(
        volume,
        ((dz, dz), (dy, dy), (dx, dx)),
        mode="constant",
        constant_values=0.0,
    )

    cz_p, cy_p, cx_p = cz + dz, cy + dy, cx + dx
    patch = padded[
        cz_p - dz : cz_p + (pz - dz),
        cy_p - dy : cy_p + (py - dy),
        cx_p - dx : cx_p + (px - dx),
    ]
    return patch


def sample_negative_centers(
    volume: np.ndarray,
    positive_centers_zyx: list,
    num_negatives: int,
    patch_size=(32, 64, 64),
    min_dist_mm: float = 30.0,
    rng: np.random.Generator = None,
) -> list:
    """Sample negative 3D centers inside the body/lung region away from known nodules."""
    if rng is None:
        rng = np.random.default_rng(42)

    z_max, y_max, x_max = volume.shape
    dz, dy, dx = patch_size[0] // 2, patch_size[1] // 2, patch_size[2] // 2

    negatives = []
    attempts = 0
    max_attempts = num_negatives * 100

    while len(negatives) < num_negatives and attempts < max_attempts:
        attempts += 1
        cz = int(rng.integers(dz, max(dz + 1, z_max - dz)))
        cy = int(rng.integers(dy, max(dy + 1, y_max - dy)))
        cx = int(rng.integers(dx, max(dx + 1, x_max - dx)))

        # Ensure patch isn't purely outside the body (air)
        local_mean = volume[cz - 4 : cz + 4, cy - 8 : cy + 8, cx - 8 : cx + 8].mean()
        if local_mean < 0.05 or local_mean > 0.85:
            continue

        # Ensure safe distance from all positive nodules (1 voxel == 1 mm after resampling)
        too_close = False
        for pz, py, px in positive_centers_zyx:
            dist = np.sqrt((cz - pz) ** 2 + (cy - py) ** 2 + (cx - px) ** 2)
            if dist < min_dist_mm:
                too_close = True
                break

        if not too_close:
            negatives.append((cz, cy, cx))

    return negatives


def build_dataset(
    raw_dir: str = "data/raw/sample",
    annotations_csv: str = "data/raw/annotations.csv",
    output_dir: str = "data/processed",
    patch_size=(32, 64, 64),
    negatives_per_positive: int = 2,
):
    os.makedirs(output_dir, exist_ok=True)
    patches_dir = os.path.join(output_dir, "patches")
    os.makedirs(patches_dir, exist_ok=True)

    df_ann = pd.read_csv(annotations_csv)
    mhd_files = sorted(glob.glob(os.path.join(raw_dir, "**", "*.mhd"), recursive=True))

    if not mhd_files:
        raise FileNotFoundError(f"No .mhd files found under {raw_dir}")

    print(f"Found {len(mhd_files)} .mhd scan(s). Processing...")
    rng = np.random.default_rng(42)
    records = []

    for mhd_path in tqdm(mhd_files):
        series_uid = Path(mhd_path).stem
        scan_ann = df_ann[df_ann["seriesuid"] == series_uid]

        itk_img = load_itk_image(mhd_path)
        itk_resampled = resample_image(itk_img, new_spacing=(1.0, 1.0, 1.0))

        # SimpleITK GetArrayFromImage returns array in (Z, Y, X) order
        vol_hu = sitk.GetArrayFromImage(itk_resampled)
        vol_norm = normalize_hu(vol_hu)

        pos_centers_zyx = []
        for idx, row in scan_ann.iterrows():
            world_xyz = (float(row["coordX"]), float(row["coordY"]), float(row["coordZ"]))
            voxel_xyz = itk_resampled.TransformPhysicalPointToIndex(world_xyz)
            center_zyx = (voxel_xyz[2], voxel_xyz[1], voxel_xyz[0])
            pos_centers_zyx.append(center_zyx)

            # Extract positive patch (+ 1 jittered augmentation for positive class balance)
            for aug_idx in range(2):
                if aug_idx == 0:
                    c_zyx = center_zyx
                else:
                    jitter = rng.integers(-3, 4, size=3)
                    c_zyx = tuple(int(c + j) for c, j in zip(center_zyx, jitter))

                patch = extract_patch(vol_norm, c_zyx, patch_size=patch_size)
                patch_name = f"{series_uid}_pos_{idx}_{aug_idx}.npy"
                np.save(os.path.join(patches_dir, patch_name), patch)
                records.append({
                    "patch_file": patch_name,
                    "seriesuid": series_uid,
                    "label": 1,
                    "diameter_mm": float(row.get("diameter_mm", 0.0)),
                    "cz": c_zyx[0],
                    "cy": c_zyx[1],
                    "cx": c_zyx[2],
                })

        # Sample negative patches for this scan
        num_neg = max(len(pos_centers_zyx) * negatives_per_positive, 4)
        neg_centers = sample_negative_centers(
            vol_norm, pos_centers_zyx, num_negatives=num_neg, patch_size=patch_size, rng=rng
        )
        for n_idx, c_zyx in enumerate(neg_centers):
            patch = extract_patch(vol_norm, c_zyx, patch_size=patch_size)
            patch_name = f"{series_uid}_neg_{n_idx}.npy"
            np.save(os.path.join(patches_dir, patch_name), patch)
            records.append({
                "patch_file": patch_name,
                "seriesuid": series_uid,
                "label": 0,
                "diameter_mm": 0.0,
                "cz": c_zyx[0],
                "cy": c_zyx[1],
                "cx": c_zyx[2],
            })

    meta_df = pd.DataFrame(records)
    meta_path = os.path.join(output_dir, "dataset_metadata.csv")
    meta_df.to_csv(meta_path, index=False)
    print(f"\nSaved {len(meta_df)} 3D patches to {patches_dir}")
    print(f"Class distribution:\n{meta_df['label'].value_counts()}")
    print(f"Metadata saved to {meta_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess LUNA16 CT scans into 3D patches.")
    parser.add_argument("--raw_dir", type=str, default="data/raw/sample")
    parser.add_argument("--annotations_csv", type=str, default="data/raw/annotations.csv")
    parser.add_argument("--output_dir", type=str, default="data/processed")
    args = parser.parse_args()

    build_dataset(
        raw_dir=args.raw_dir,
        annotations_csv=args.annotations_csv,
        output_dir=args.output_dir,
    )
