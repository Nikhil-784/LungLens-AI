import os
import sys
import json
import glob
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch
import matplotlib.pyplot as plt
import streamlit as st

# Allow importing from src/
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from preprocess import load_itk_image, resample_image, normalize_hu, extract_patch
from explain import GradCAM3D, load_trained_model, scan_full_volume

st.set_page_config(
    page_title="LungLens-AI | 3D Pulmonary Nodule Screening",
    page_icon="🫁",
    layout="wide",
)


@st.cache_resource
def get_model_and_cam(model_path: str = "models/lunglens_3d.pth"):
    device = torch.device("cpu")  # Reliable & fast for single-patch Grad-CAM backward hooks
    model = load_trained_model(model_path, device=device)
    gradcam = GradCAM3D(model, target_layer=model.layer3)
    return model, gradcam, device


@st.cache_data
def load_and_prepare_scan(mhd_path: str):
    itk_img = load_itk_image(mhd_path)
    itk_resampled = resample_image(itk_img, new_spacing=(1.0, 1.0, 1.0))
    vol_hu = sitk.GetArrayFromImage(itk_resampled)
    vol_norm = normalize_hu(vol_hu)
    return vol_norm


def render_slice_with_cam(ct_slice: np.ndarray, cam_slice: np.ndarray, show_cam: bool, title: str):
    fig, ax = plt.subplots(figsize=(4.5, 4.5), dpi=130)
    ax.imshow(ct_slice, cmap="gray", vmin=0.0, vmax=1.0)
    if show_cam:
        ax.imshow(cam_slice, cmap="jet", alpha=0.42, vmin=0.0, vmax=1.0)
    ax.set_title(title, fontsize=10, fontweight="bold", color="#111827")
    ax.axis("off")
    plt.tight_layout(pad=0.2)
    return fig


# --- Sidebar ---
st.sidebar.title("🫁 LungLens-AI")
st.sidebar.caption("3D Residual CNN + Volumetric Grad-CAM for CT Nodule Detection")

metrics_path = "models/metrics.json"
if os.path.exists(metrics_path):
    with open(metrics_path) as f:
        metrics = json.load(f)
    st.sidebar.subheader("Validation Metrics")
    c1, c2 = st.sidebar.columns(2)
    c1.metric("AUC-ROC", f"{metrics.get('auc_roc', 0):.3f}")
    c2.metric("Sensitivity", f"{metrics.get('sensitivity_recall', 0)*100:.1f}%")
    c3, c4 = st.sidebar.columns(2)
    c3.metric("Precision", f"{metrics.get('precision', 0)*100:.1f}%")
    c4.metric("Accuracy", f"{metrics.get('accuracy', 0)*100:.1f}%")

st.sidebar.divider()
mode = st.sidebar.radio(
    "Inspection Mode",
    ["Full 3D CT Scan Screening", "Processed 3D Patch Explorer"],
)
show_cam = st.sidebar.toggle("Overlay 3D Grad-CAM Heatmap", value=True)
st.sidebar.info(
    "**Disclaimer:** Research prototype trained on LUNA16 CT data. Not intended for clinical diagnosis."
)

# --- Load Model ---
model_path = "models/lunglens_3d.pth"
if not os.path.exists(model_path):
    st.error("Model weights not found at `models/lunglens_3d.pth`. Run `python src/train.py` first.")
    st.stop()

model, gradcam, device = get_model_and_cam(model_path)

# ==========================================
# MODE 1: FULL 3D CT SCAN SCREENING
# ==========================================
if mode == "Full 3D CT Scan Screening":
    st.title("Full 3D CT Scan Screening & Nodule Localization")

    sample_mhds = sorted(glob.glob("data/raw/**/*.mhd", recursive=True))
    source_choice = st.radio(
        "Select CT Scan Source",
        ["Sample Dataset (.mhd in data/raw)", "Upload .mhd + .raw Files"],
        horizontal=True,
    )

    active_mhd_path = None
    if source_choice == "Sample Dataset (.mhd in data/raw)":
        if not sample_mhds:
            st.warning("No `.mhd` files found in `data/raw/`.")
        else:
            selected_mhd = st.selectbox(
                "Choose CT Series UID",
                sample_mhds,
                format_func=lambda p: Path(p).stem,
            )
            active_mhd_path = selected_mhd
    else:
        uploaded_files = st.file_uploader(
            "Upload both the `.mhd` header and matching `.raw` binary file",
            type=["mhd", "raw"],
            accept_multiple_files=True,
        )
        if uploaded_files:
            tmp_dir = tempfile.mkdtemp()
            mhd_candidate = None
            for uf in uploaded_files:
                dest = os.path.join(tmp_dir, uf.name)
                with open(dest, "wb") as out_f:
                    out_f.write(uf.getbuffer())
                if uf.name.endswith(".mhd"):
                    mhd_candidate = dest
            if mhd_candidate and len(uploaded_files) >= 2:
                active_mhd_path = mhd_candidate
            else:
                st.info("Please upload both the `.mhd` and `.raw` files together.")

    if active_mhd_path:
        with st.spinner("Resampling 3D CT scan to 1.0 mm isotropic spacing..."):
            vol_norm = load_and_prepare_scan(active_mhd_path)

        st.caption(f"Resampled Volume Shape (Z, Y, X): `{vol_norm.shape}` voxels (1 mm³ isotropic)")

        with st.spinner("Running 3D sliding-window inference across lung volume..."):
            detections = scan_full_volume(vol_norm, model, device=device, top_k=5)

        # Also check if ground-truth annotations exist for comparison
        ann_path = "data/raw/annotations.csv"
        series_uid = Path(active_mhd_path).stem
        gt_count = 0
        if os.path.exists(ann_path):
            df_ann = pd.read_csv(ann_path)
            gt_rows = df_ann[df_ann["seriesuid"] == series_uid]
            gt_count = len(gt_rows)

        col_m1, col_m2, col_m3 = st.columns(3)
        col_m1.metric("Top Candidate Regions Found", len(detections))
        col_m2.metric("Highest Nodule Confidence", f"{detections[0]['probability']*100:.1f}%" if detections else "N/A")
        col_m3.metric("Annotated Nodules (Ground Truth)", gt_count if gt_count > 0 else "Unlabeled Scan")

        if detections:
            det_labels = [
                f"Candidate #{i+1} — Confidence: {d['probability']*100:.1f}% | Voxel (Z={d['cz']}, Y={d['cy']}, X={d['cx']})"
                for i, d in enumerate(detections)
            ]
            chosen_idx = st.selectbox(
                "Inspect Candidate Nodule Region",
                range(len(detections)),
                format_func=lambda i: det_labels[i],
            )
            cand = detections[chosen_idx]
            patch = extract_patch(vol_norm, (cand["cz"], cand["cy"], cand["cx"]), patch_size=(32, 64, 64))
            patch_t = torch.from_numpy(patch).unsqueeze(0).unsqueeze(0).to(device)
            prob, heatmap = gradcam.generate(patch_t)

            st.subheader(f"3D Orthogonal Views + Grad-CAM (Confidence: {prob*100:.1f}%)")
            z_off = st.slider("Axial Slice Offset within 3D Patch (Z)", 0, 31, 16)

            v1, v2, v3 = st.columns(3)
            with v1:
                fig_ax = render_slice_with_cam(
                    patch[z_off, :, :], heatmap[z_off, :, :], show_cam, f"Axial View (Z={z_off})"
                )
                st.pyplot(fig_ax)
                plt.close(fig_ax)
            with v2:
                fig_cor = render_slice_with_cam(
                    patch[:, 32, :], heatmap[:, 32, :], show_cam, "Coronal Cross-Section (Y=32)"
                )
                st.pyplot(fig_cor)
                plt.close(fig_cor)
            with v3:
                fig_sag = render_slice_with_cam(
                    patch[:, :, 32], heatmap[:, :, 32], show_cam, "Sagittal Cross-Section (X=32)"
                )
                st.pyplot(fig_sag)
                plt.close(fig_sag)

# ==========================================
# MODE 2: PROCESSED 3D PATCH EXPLORER
# ==========================================
else:
    st.title("Processed 3D Patch & Grad-CAM Explorer")
    meta_path = "data/processed/dataset_metadata.csv"
    patches_dir = "data/processed/patches"

    if not os.path.exists(meta_path):
        st.warning("No processed dataset found. Run `python src/preprocess.py` first.")
        st.stop()

    meta_df = pd.read_csv(meta_path)
    idx = st.selectbox(
        "Select Processed 3D Patch",
        range(len(meta_df)),
        format_func=lambda i: (
            f"{meta_df.iloc[i]['patch_file']} | "
            f"{'POSITIVE Nodule' if meta_df.iloc[i]['label'] == 1 else 'NEGATIVE Tissue'} "
            f"({meta_df.iloc[i]['diameter_mm']:.1f} mm)"
        ),
    )
    row = meta_df.iloc[idx]
    patch = np.load(os.path.join(patches_dir, row["patch_file"])).astype(np.float32)
    patch_t = torch.from_numpy(patch).unsqueeze(0).unsqueeze(0).to(device)
    prob, heatmap = gradcam.generate(patch_t)

    c1, c2, c3 = st.columns(3)
    c1.metric("Ground Truth", "Nodule (1)" if row["label"] == 1 else "Non-Nodule (0)")
    c2.metric("Model Probability", f"{prob*100:.1f}%")
    c3.metric("Annotated Diameter", f"{row['diameter_mm']:.2f} mm" if row["diameter_mm"] > 0 else "N/A")

    z_slice = st.slider("Scrub Depth Slice (Z: 0 to 31)", 0, patch.shape[0] - 1, patch.shape[0] // 2)

    col_left, col_right = st.columns(2)
    with col_left:
        fig_raw = render_slice_with_cam(
            patch[z_slice], heatmap[z_slice], False, f"Raw CT Lung Window (Z={z_slice})"
        )
        st.pyplot(fig_raw)
        plt.close(fig_raw)
    with col_right:
        fig_cam = render_slice_with_cam(
            patch[z_slice], heatmap[z_slice], show_cam, f"3D Grad-CAM Attention (Z={z_slice})"
        )
        st.pyplot(fig_cam)
        plt.close(fig_cam)
