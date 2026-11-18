# Smile Detection

A deep learning course project for detecting smiles in video.

## Prepare GENKI-4K

Use Python 3.10 or newer. Dataset preparation uses only the Python standard library.
From the repository root in PowerShell, download and extract the legacy
GENKI-4K Face, Expression, and Pose Dataset:

```powershell
New-Item -ItemType Directory -Force data/genki4k
curl.exe --fail --location --output data/genki4k.tar https://mplab.ucsd.edu/398/media/genki4k.tar
tar -xf data/genki4k.tar -C data/genki4k
python prepare_genki.py data/genki4k
```

The script checks the image-to-label mapping and writes
`data/genki4k_splits.csv`. Image paths are relative to the extracted dataset.
The manifest contains the smile label (0 or 1), head pose in radians, and
the assigned split. The default seed is 42, with approximately 80% training,
10% validation, and 10% test data, stratified by smile label. The split is
at image level. It does not guarantee that subjects are disjoint.

Dataset source and credit: [UC San Diego MPLab, The MPLab GENKI Database,
GENKI-4K Subset](https://mplab.ucsd.edu/398/).

## Crop faces

After creating the split manifest, run from the repository root:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
New-Item -ItemType Directory -Force data/models
curl.exe --fail --location --output data/models/face_detection_yunet_2023mar.onnx https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
.venv\Scripts\python.exe preprocess_faces.py
```

The script uses the pretrained YuNet face detector from
[OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
with a confidence threshold of 0.9. It selects the highest-confidence detection
when multiple faces are found. Detection uses color images scaled to a maximum
dimension of 320 pixels. The grayscale crop is taken from the original image.
A square around the detection includes 12% margin on each side of its longest
dimension. Edge replication pads crops at image boundaries, preserving aspect
ratio before resizing to 96 × 96 pixels.

Output crops and `faces.csv` are in `data/preprocessed_yunet/`. The manifest
preserves original labels and splits and records the bounding box, confidence,
and detection count for review. Use rows with `status=ok` for model input.
Remaining rows report unreadable images or images with no detected face.
Detection confidence does not guarantee correct cropping. Review sample crops
and ambiguous images before training. Earlier Haar outputs in
`data/preprocessed/` are superseded by this directory.

YuNet model SHA256:
`8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`.
The upstream model directory is MIT licensed.
