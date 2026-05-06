# HepatoScan AI — Setup Guide

## Project Structure
```
liver_segmentation_app/
├── app.py               ← Flask backend
├── requirements.txt
├── templates/
│   └── index.html       ← Frontend UI
├── uploads/             ← temp (auto-created)
└── results/             ← temp (auto-created)
```

---

## Step 1 — Install dependencies

Open a terminal in VS Code (`Ctrl+`` `) and run:

```bash
pip install -r requirements.txt
```

> If you have a CUDA GPU, also install the matching torch+cu version from https://pytorch.org/get-started/locally/

---

## Step 2 — Verify model path

Open `app.py` and confirm this line matches your file location:

```python
MODEL_PATH = r"C:\Users\GAYATHRI\Downloads\best_metric_model.pth"
```

---

## Step 3 — Run the app

```bash
python app.py
```

You should see:
```
[INFO] Using device: cuda          ← or cpu
[INFO] Model loaded successfully!
 * Running on http://127.0.0.1:5000
```

---

## Step 4 — Open in browser

Navigate to: **http://localhost:5000**

---

## Usage

1. Click the drop zone (or drag-and-drop) to select a `.nii` or `.nii.gz` CT file
2. Click **Run Segmentation**
3. Wait ~30–90 seconds (GPU) or several minutes (CPU)
4. View liver/tumor volumes, detection status, and overlaid slice images

---

## Notes

- Input: any liver CT in NIfTI format (same preprocessing as training: HU –17 to 200, 1.5×1.5×2 mm spacing)
- Output: pixel-level masks (green = liver, red = tumor) + volumetric stats
- For CPU-only machines inference will be slow — consider reducing `sw_batch_size` in `app.py` from 4 to 1
