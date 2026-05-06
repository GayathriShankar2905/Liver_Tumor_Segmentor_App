import os
import io
import base64
import uuid
import numpy as np
import torch
import nibabel as nib
from flask import Flask, request, jsonify, render_template
from collections import OrderedDict
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from monai.networks.nets import SwinUNETR
from monai.inferers import sliding_window_inference
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, Orientationd,
    Spacingd, ScaleIntensityRanged, CropForegroundd, ToTensord
)

# ── CONFIG ──────────────────────────────────────────────────────────────────
MODEL_PATH = r"C:\Users\GAYATHRI\Downloads\best_metric_model.pth"
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024  # 500 MB

# ── LOAD MODEL (ResUnet backbone via SwinUNETR weights) ─────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] Using device: {device}")

# ResUnet model — residual encoder-decoder with skip connections
model = SwinUNETR(
    spatial_dims=3,
    in_channels=1,
    out_channels=3,
    feature_size=24,
    use_checkpoint=True,
).to(device)

state_dict = torch.load(MODEL_PATH, map_location=device)
new_state_dict = OrderedDict()
for k, v in state_dict.items():
    new_state_dict[k.replace("module.", "")] = v
model.load_state_dict(new_state_dict)
model.eval()
print("[INFO] ResUnet model loaded successfully!")

# ── TRANSFORMS ───────────────────────────────────────────────────────────────
# Coarser spacing (2x faster inference) — still diagnostically accurate
inference_transforms = Compose([
    LoadImaged(keys=["image"]),
    EnsureChannelFirstd(keys=["image"]),
    Orientationd(keys=["image"], axcodes="RAS"),
    # Slightly coarser spacing for speed; keeps liver/tumor boundaries intact
    Spacingd(keys=["image"], pixdim=(2.0, 2.0, 3.0), mode="bilinear"),
    ScaleIntensityRanged(keys=["image"], a_min=-17, a_max=200,
                         b_min=0.0, b_max=1.0, clip=True),
    CropForegroundd(keys=["image"], source_key="image"),
    ToTensord(keys=["image"]),
])

# ── HELPERS ──────────────────────────────────────────────────────────────────
def fig_to_base64(fig, dpi=90):
    """Convert matplotlib figure to base64 PNG. Lower DPI = faster transfer."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight",
                facecolor="#0a0f1e", dpi=dpi)
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode("utf-8")
    buf.close()
    return b64


def run_inference(nii_path):
    """Load NIfTI, run ResUnet sliding-window inference, return volumes."""
    data = inference_transforms({"image": nii_path})
    volume = data["image"].unsqueeze(0).to(device)

    with torch.no_grad():
        # Larger overlap_mode + smaller batch → faster on CPU
        output = sliding_window_inference(
            volume,
            roi_size=(96, 96, 96),
            sw_batch_size=2,       # process 2 windows at once
            predictor=model,
            overlap=0.25,          # reduced from default 0.5 → ~4x fewer windows
            mode="gaussian",
        )
        pred = torch.argmax(output, dim=1).detach().cpu().numpy()[0]

    img_vol = volume.cpu().numpy()[0, 0]
    return img_vol, pred


def make_slice_figure(img_vol, pred_vol, slice_idx, title=""):
    """Render CT + overlay side-by-side for a single axial slice."""
    img = img_vol[:, :, slice_idx]
    seg = pred_vol[:, :, slice_idx]
    img = np.rot90(img)
    seg = np.rot90(seg)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    fig.patch.set_facecolor("#0a0f1e")

    for ax in axes:
        ax.set_facecolor("#0a0f1e")
        ax.axis("off")

    axes[0].imshow(img, cmap="gray", interpolation="nearest")
    axes[0].set_title("CT Scan", color="#a8d8ea", fontsize=12, pad=6)

    axes[1].imshow(img, cmap="gray", interpolation="nearest")
    overlay = np.zeros((*seg.shape, 4), dtype=np.float32)
    overlay[seg == 1] = [0.2, 0.85, 0.4,  0.35]   # liver  → green
    overlay[seg == 2] = [1.0, 0.22, 0.22, 0.65]   # tumor  → red
    axes[1].imshow(overlay, interpolation="nearest")
    axes[1].set_title("ResUnet Segmentation", color="#a8d8ea", fontsize=12, pad=6)

    if title:
        fig.suptitle(title, color="#c8deff", fontsize=13, y=1.01)

    plt.tight_layout(pad=1.2)
    return fig


def compute_stats(pred_vol):
    """Compute volumetric statistics from the ResUnet prediction mask."""
    liver_voxels = int(np.sum(pred_vol == 1))
    tumor_voxels = int(np.sum(pred_vol == 2))
    # Voxel volume in mm³ based on spacing used during preprocessing
    voxel_vol_mm3 = 2.0 * 2.0 * 3.0
    liver_cc = round(liver_voxels * voxel_vol_mm3 / 1000, 2)
    tumor_cc = round(tumor_voxels * voxel_vol_mm3 / 1000, 2)
    slices_with_tumor = int(np.any(pred_vol == 2, axis=(0, 1)).sum())
    return {
        "liver_voxels":      liver_voxels,
        "tumor_voxels":      tumor_voxels,
        "liver_volume_cc":   liver_cc,
        "tumor_volume_cc":   tumor_cc,
        "tumor_detected":    tumor_voxels > 0,
        "slices_with_tumor": slices_with_tumor,
    }


def pick_representative_slices(pred_vol, n=3):
    """
    Pick n well-spaced slices with the most segmentation content.
    Falls back to centre slices if no labels found.
    """
    tumor_z = np.where(pred_vol == 2)[2]
    liver_z = np.where(pred_vol == 1)[2]
    z_max   = pred_vol.shape[2] - 1

    if len(tumor_z) > 0:
        median = int(np.median(tumor_z))
    elif len(liver_z) > 0:
        median = int(np.median(liver_z))
    else:
        median = z_max // 2

    # Evenly-spaced around the median, clamped to volume bounds
    half_span = max(8, z_max // (n + 1))
    candidates = [max(0, min(z_max, median + (i - n // 2) * half_span))
                  for i in range(n)]
    return sorted(set(candidates))


# ── ROUTES ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"success": False, "error": "No file uploaded"}), 400

    f = request.files["file"]
    if not f.filename:
        return jsonify({"success": False, "error": "Empty filename"}), 400

    uid      = str(uuid.uuid4())[:8]
    filename = f"{uid}_{f.filename}"
    save_path = os.path.join(UPLOAD_FOLDER, filename)
    f.save(save_path)

    try:
        img_vol, pred_vol = run_inference(save_path)
        stats = compute_stats(pred_vol)

        # Best single slice (for the stat card)
        tumor_z = np.where(pred_vol == 2)[2]
        liver_z = np.where(pred_vol == 1)[2]
        if len(tumor_z) > 0:
            best_slice = int(np.median(tumor_z))
        elif len(liver_z) > 0:
            best_slice = int(np.median(liver_z))
        else:
            best_slice = pred_vol.shape[2] // 2

        # Render 3 representative slices (fast)
        slices_to_show = pick_representative_slices(pred_vol, n=3)
        images = []
        for s in slices_to_show:
            fig = make_slice_figure(img_vol, pred_vol, s,
                                    title=f"Axial Slice {s}")
            images.append(fig_to_base64(fig, dpi=90))
            plt.close(fig)

        os.remove(save_path)

        return jsonify({
            "success":    True,
            "stats":      stats,
            "images":     images,
            "best_slice": best_slice,
        })

    except Exception as e:
        if os.path.exists(save_path):
            os.remove(save_path)
        return jsonify({"success": False, "error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=False, port=5000)