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
.venv\Scripts\python.exe preprocess_faces.py
```

The script uses OpenCV's bundled frontal-face Haar cascade and selects the
largest detection in each dataset image. It adds a 12% margin on each side
before resizing each grayscale crop to 96 × 96 pixels. It writes PNG crops
and `data/preprocessed/faces.csv`, keeping the original split and label for
each row. Use rows with `status=ok` for training and evaluation. The remaining
rows report images that could not be decoded or had no detected face.
