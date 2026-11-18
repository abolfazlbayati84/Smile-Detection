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

## Train the baseline CNN

Use Python 3.11 for the environment used in this project. For an NVIDIA GPU,
install the CUDA build of PyTorch before installing the remaining requirements:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe train_baseline.py
```

For a CPU environment, replace the PyTorch installation command with:

```powershell
.venv\Scripts\python.exe -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
```

The default device is CUDA when available, otherwise CPU. Use `--device cpu`
to explicitly train on the CPU. Each run needs a new output directory, such as
`--output runs/baseline_second`.

The CNN learns from scratch using three convolution/ReLU/max-pooling blocks
(16, 32, 64 channels), adaptive pooling, and a 128-unit dense layer with 40%
dropout. It accepts grayscale 96 × 96 crops normalized to [-1, 1] and returns
one smile logit. Sigmoid gives the smile score, with a default threshold of 0.5.
Training-only augmentation includes random horizontal flips and small brightness
changes. Adam uses a learning rate of 0.001 and weight decay of 0.0001, with
batch size 64. The default seed is 42.

Training runs for at most 30 epochs and stops after 7 epochs without improvement
in validation binary cross-entropy. Test images are reserved for final evaluation.
Metrics apply to successfully detected faces, so detection failures must be
reported separately in end-to-end evaluation.

The run directory contains:

- `best.pt`: best weights, epoch, validation metrics, and configuration.
- `config.json`: settings, split counts, library version, and manifest SHA256.
- `history.csv`: training and validation loss, accuracy, and F1 per epoch.
- `learning_curves.png`: loss and accuracy curves.
- `summary.json`: best epoch, duration, and checkpoint reload verification.

Load the saved model for inference with `smile_model.load_model(path, device)`
and use `smile_model.image_tensor(gray_crop)` for the same input normalization.
Saved runs remain local and are excluded from Git.

### Baseline run

The initial run used PyTorch 2.7.1+cpu, seed 42, and the YuNet crop manifest.
CUDA installation failed its download integrity check, so this run used CPU.
Training completed 25 epochs in approximately 213 seconds, with early stopping.
Epoch 18 was selected by minimum validation loss. Its reloaded checkpoint
reproduced the saved validation metrics:

| Metric | Validation result |
| --- | ---: |
| Images | 395 |
| Accuracy | 90.89% |
| F1 (smile class) | 91.51% |
| Binary cross-entropy | 0.21864 |

The training subset contained 3,125 usable face crops. These validation scores
describe the model-selection subset. Final test evaluation remains a later step.
