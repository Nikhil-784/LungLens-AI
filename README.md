# 🫁 LungLens-AI: 3D Volumetric Pulmonary Nodule Screening & Explainability

An end-to-end deep learning pipeline for automated 3D lung nodule detection in chest CT scans (LUNA16), combining isotropic volumetric preprocessing, a 3D Residual CNN (`LungLens3DNet`), 3D Grad-CAM saliency mapping, and an interactive Streamlit diagnostic explorer.

## Key Features
- **Volumetric CT Preprocessing (`src/preprocess.py`):** Loads `.mhd`/`.raw` MetaImage scans via `SimpleITK`, resamples to uniform `1.0 × 1.0 × 1.0 mm` isotropic voxel spacing, clips Hounsfield Units to the lung window (`[-1000, 400] HU`), and extracts balanced positive/negative `32 × 64 × 64` 3D patches.
- **3D Residual CNN (`src/model.py`, `src/train.py`):** PyTorch 3D convolutional network with residual skip connections, `BCEWithLogitsLoss` class-imbalance weighting, cosine annealing learning rate schedule, and Apple Silicon (MPS) / CUDA / CPU acceleration.
- **3D Grad-CAM & Sliding-Window Screening (`src/explain.py`):** Generates volumetric attention heatmaps from the final 3D residual block and performs full-scan sliding-window candidate localization with 3D non-maximum suppression.
- **Interactive Diagnostic Dashboard (`app.py`):** Streamlit web interface supporting both full-CT volumetric screening and orthogonal (Axial, Coronal, Sagittal) slice inspection with toggleable Grad-CAM overlays.

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Extract 3D patches from LUNA16 .mhd scans
python src/preprocess.py --raw_dir data/raw/sample --annotations_csv data/raw/annotations.csv

# 3. Train the 3D Residual CNN
python src/train.py --epochs 20

# 4. Launch the interactive dashboard
streamlit run app.py
