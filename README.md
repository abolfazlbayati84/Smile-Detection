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

## Transfer learning

Run the frozen-backbone MobileNetV3-Small experiment after the baseline:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe train_transfer.py
```

The script downloads official `IMAGENET1K_V1` weights into `data/torch/`
on its first run. The model and weights are documented by
[Torchvision](https://docs.pytorch.org/vision/0.22/models/generated/torchvision.models.mobilenet_v3_small.html).
The backbone was pretrained on ImageNet-1K. Its parameters and batch-normalization
statistics stay fixed while a new 576 → 128 → 1 binary classifier learns on GENKI-4K.
The classifier uses ReLU, dropout 0.4, Adam with learning rate 0.001, and weight
decay 0.0001. Selection uses minimum validation binary cross-entropy, with at most
30 epochs and patience 7, matching the baseline selection rule.

This experiment uses the same successful YuNet grayscale crops and split manifest
as the baseline, verified by SHA256. It repeats the grayscale channel three times
and applies the official ImageNet weights transforms: resize to 256, center crop
to 224, and channel-specific ImageNet normalization. The original crop and a
horizontal flip both contribute training features. Validation images get no
augmentation. Brightness augmentation from the baseline is omitted because this
experiment caches features from the frozen backbone.

Features are computed once in memory and the head is trained on the cached
features. A checkpoint includes the complete backbone and classifier, so inference
needs neither a feature cache nor an additional weights download. After training,
validation runs through the reloaded full model using images, checking agreement
with cached-feature metrics. The script also checks that all frozen parameters
and batch-normalization statistics stayed unchanged.

Results go to `runs/transfer_mobilenet/`, with the same history, curves,
configuration, checkpoint, and summary files as the baseline, plus
`comparison.json`. Use a new `--output` directory for each run. The `--baseline`
argument identifies the baseline run used for comparison.

For inference, use `transfer_model.load_transfer_model(path, device)` and
`transfer_model.transfer_image_tensor(gray_crop)`. Apply sigmoid to the output
logit and threshold at 0.5. This experiment trains the classification head only.

The initial CPU run used seed 42 and completed 22 epochs, selecting epoch 15
by minimum validation loss. Its complete reloaded model reproduced cached-feature
validation, and the backbone state remained unchanged. Extraction, training,
and reload verification took approximately 41 seconds.

| Validation metric (395 crops) | Baseline CNN | Frozen MobileNetV3 |
| --- | ---: | ---: |
| Accuracy | 90.89% | 88.10% |
| F1 (smile class) | 91.51% | 89.20% |
| Binary cross-entropy | 0.21864 | 0.28690 |

The baseline performs better in this experiment. Input resolution, normalization,
training augmentation, architecture, and initialization differ, so the comparison
measures these complete training setups. It does not isolate the effect of
ImageNet pretraining. Fine-tuning the backbone has not been performed in this run.

## Eye alignment experiment

Generate a separate aligned dataset and train the baseline architecture on it:

```powershell
.venv\Scripts\python.exe preprocess_faces.py --align
.venv\Scripts\python.exe train_baseline.py --manifest data/preprocessed_aligned/faces.csv --output runs/baseline_aligned --device cpu
```

YuNet detection and highest-confidence face selection use the same parameters
as square cropping. The eye landmarks determine a similarity transform with
rotation, uniform scaling, and translation. Eyes are ordered by image x position
and mapped to (30.72, 34.56) and (65.28, 34.56) in a 96 × 96 output. The source
grayscale image is warped directly with bilinear interpolation and replicated
edge padding. Eye positions that are non-finite or less than one source pixel
apart are recorded as `invalid_landmarks` and excluded from model input.

The new manifest records preprocessing type and all five source landmarks.
Training stores the preprocessing type in its configuration and checkpoint.
For inference with aligned weights, apply `preprocess_faces.align_face(gray, face)`
to the original grayscale image and the YuNet detection, followed by
`smile_model.image_tensor`. The experiment uses the original training script,
CNN architecture, seed, augmentation, optimizer, and checkpoint selection rule.
It compares the complete alignment preprocessing against square crops.

The initial aligned CPU run completed 23 epochs and selected epoch 16 by
minimum validation loss, taking approximately 170 seconds. All 4,000 manifest
rows preserved their original labels, splits, and detection status. Both runs
used the same 3,125 training crops and 395 validation crops. All 3,910 aligned
outputs were checked for size and format, and the transformed eye coordinates
were verified. Ordinary and strongly tilted examples were visually reviewed.

| Validation metric (395 crops) | Square crops | Eye-aligned crops |
| --- | ---: | ---: |
| Accuracy | 90.89% | 92.41% |
| F1 (smile class) | 91.51% | 92.99% |
| Binary cross-entropy | 0.21864 | 0.18246 |

The accuracy gain is 1.52 percentage points in this seed-42 experiment.
The new weights and curves are in `runs/baseline_aligned/`, with a comparison
in `comparison.json`. The preview is `data/alignment-preview.png`.
This is two-dimensional eye alignment. It does not reconstruct a frontal
view from out-of-plane head rotation. Final test evaluation is still pending.

## Fine-tuned EfficientNet and ResNet

Run two additional ImageNet-pretrained models on the aligned crop manifest:

```powershell
.venv\Scripts\python.exe train_finetune.py --architecture efficientnet_b0 --output runs/finetune_efficientnet_b0 --device cpu
.venv\Scripts\python.exe train_finetune.py --architecture resnet18 --output runs/finetune_resnet18 --device cpu
```

The official models and weights are described in the Torchvision documentation
for [EfficientNet-B0](https://docs.pytorch.org/vision/0.22/models/generated/torchvision.models.efficientnet_b0.html)
and [ResNet18](https://docs.pytorch.org/vision/0.22/models/generated/torchvision.models.resnet18.html).
Weights are cached in `data/torch/`. Model comparison requires the same manifest
SHA256 as the aligned CNN run. The test subset is reserved for final evaluation.

Both models accept the baseline's normalized 96 × 96 grayscale tensor. Their
forward pass repeats it across three channels, resizes the full crop to
160 × 160 using bilinear interpolation, and applies ImageNet channel
normalization. The 160-pixel input is a CPU runtime choice and differs from
the weights' standard 224-pixel ImageNet evaluation transforms. All preprocessing
is part of the loaded model apart from alignment and baseline tensor conversion.

The initial two epochs train a dropout-0.4 linear classification head at learning
rate 0.001. Remaining epochs update the last two EfficientNet feature blocks or
ResNet's layer4, with backbone learning rate 0.0001 and head rate 0.001.
AdamW uses weight decay 0.0001, batch size 32, and seed 42. A cosine scheduler
decays learning rates during fine-tuning. Earlier blocks stay frozen and
batch-normalization running statistics stay fixed throughout. Training uses the
baseline's random horizontal flips and small brightness changes.

Each run allows 16 total epochs. Fine-tuning stops after five epochs without
improving its validation loss. The checkpoint with minimum validation loss over
all epochs is retained and verified by reloading. Run outputs follow the previous
history, configuration, curves, summary, and full checkpoint format. Use a new
output directory for reruns.

For inference, load weights with `finetune_model.load_finetuned_model`, align the
source face, and convert it with `smile_model.image_tensor`. The model produces
one logit per face. Apply sigmoid and the default threshold of 0.5.

Compare completed runs with:

```powershell
.venv\Scripts\python.exe compare_models.py runs/baseline runs/baseline_aligned runs/transfer_mobilenet runs/finetune_efficientnet_b0 runs/finetune_resnet18
```

The comparison checks each training manifest's hash and requires identical usable
validation images and labels. It writes `runs/model_comparison.json` and orders
the runs by validation binary cross-entropy, following checkpoint selection.

After both fine-tuning runs finish, evaluate a fixed three-model ensemble:

```powershell
.venv\Scripts\python.exe evaluate_ensemble.py
.venv\Scripts\python.exe compare_models.py runs/baseline runs/baseline_aligned runs/transfer_mobilenet runs/finetune_efficientnet_b0 runs/finetune_resnet18 runs/ensemble_aligned
```

The ensemble averages sigmoid probabilities from the aligned baseline,
EfficientNet-B0, and ResNet18 with equal weights, then thresholds at 0.5.
Its weights are fixed before comparing ensemble validation results.
`runs/ensemble_aligned/ensemble.json` records the component checkpoint paths
and their SHA256 hashes. Run from the repository root and load it with
`ensemble_model.load_ensemble`. Each component uses the same aligned crop
tensor, with its own model-specific resizing and normalization.

The initial seed-42 CPU experiments produced the following results on the same
395 validation images:

| Model/setup | Accuracy | F1 (smile) | Binary cross-entropy |
| --- | ---: | ---: | ---: |
| Baseline, square crops | 90.89% | 91.51% | 0.21864 |
| Baseline, eye-aligned crops | 92.41% | 92.99% | 0.18246 |
| Frozen MobileNetV3, square crops | 88.10% | 89.20% | 0.28690 |
| Fine-tuned EfficientNet-B0, aligned | 91.14% | 91.76% | 0.23729 |
| Fine-tuned ResNet18, aligned | **94.94%** | **95.35%** | 0.14423 |
| Equal-probability aligned ensemble | 94.68% | 95.06% | **0.14065** |

EfficientNet completed 14 epochs and selected epoch 9, taking about 604 seconds.
ResNet18 completed 10 epochs and selected epoch 5, taking about 476 seconds.
Both selected checkpoints reproduced their saved validation metrics after
reloading. ResNet18 has the highest validation accuracy in these runs, improving
on the aligned baseline by 2.53 percentage points. The ensemble has the lowest
validation binary cross-entropy. Each individual checkpoint was selected by
minimum validation loss. These are model-selection results from one seed;
the reserved test subset is still needed for final evaluation.

## Systematic study with leakage controls

The earlier experiments used an image-level split. A subsequent audit found
five cross-partition exact-duplicate pairs and additional face-similarity
candidates. Their reported validation scores are historical reference results.
The systematic study uses a separately audited development manifest.

```powershell
curl.exe --fail --location --output data/models/face_recognition_sface_2021dec.onnx https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx
.venv\Scripts\python.exe audit_data.py
.venv\Scripts\python.exe run_study.py
```

Audit uses decoded-image SHA256, perceptual similarity with a strict pixel
correlation check, and fixed SFace cosine similarity threshold 0.45.
[SFace from OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface)
is an Apache-2.0 face-recognition utility used for grouping only.
It is not the smile classifier. Original test membership stays fixed.
Development images grouped with test images are quarantined. Training images
grouped with validation images are also quarantined. The audit retained
3,021 usable training images, 390 validation images, and the original 390 usable
test images out of 400. It quarantined 109 development images.
All detected connected groups are partition-disjoint after quarantine.
Grouping is heuristic and can conservatively exclude different people.
GENKI-4K has no supplied person identifiers, so ground-truth identity disjointness
cannot be certified from these checks.

Every raster is generated directly from the original source at the target
resolution. Source-file hashes, manifest hashes, code fingerprints, and cache
keys track inputs. RGB/grayscale, 96/160/224 resolution, alignment, margins,
eye targets, CLAHE, gamma, mild Gaussian denoising, and augmentation settings
are compared. Augmentation runs only on training data.
The scratch CNN retains its three convolution blocks and dense classifier.
For deterministic GPU backpropagation at larger inputs, its final pooling uses
a centered region and non-overlapping average pooling to 6 × 6 features.

The search covers the original CNN, MobileNetV3-Small, EfficientNet-B0, and
ResNet18. All runs start from random initialization or official ImageNet weights.
No previously trained GENKI-4K checkpoints initialize this study.
The code is original project code. The document permits pretrained weights
from another dataset and ready-made face detection utilities.

The protocol is saved before training in `runs/systematic_v1/protocol.json`.
Search is sequential and bounded. Each preprocessing stage carries its best
setting into the next stage, followed by six joint hyperparameter candidates.
Initial screening uses four epochs and a fixed class-stratified 35% subset of
training data, while validation always uses the complete audited validation set.
Three screened candidates per architecture restart with the full training set
for up to 12 epochs. The best two continue to at most 30 epochs with patience 7.
The selected configuration is replicated with training seeds 42, 17, and 73.
Screening and promotion are limited-budget comparisons, not proof of a global
optimum or an exhaustive Cartesian search.

Primary selection is maximum validation accuracy, with binary cross-entropy
as tie-breaker. This selection rule is fixed for the new study.
Hyperparameter candidates vary learning rates, weight decay, dropout, batch size,
head width, trainable feature depth, and updating versus freezing BatchNorm
statistics. CUDA deterministic algorithms are enabled. Logical batches larger
than 16 use gradient accumulation with physical microbatches of 16.
This keeps the effective optimizer batch size while recording the smaller
BatchNorm batch size.

Epoch checkpoints include optimizer/scheduler and Python, NumPy, CPU and CUDA
random states. Interrupted runs resume from the last completed epoch.
Per-trial and study-level file locks prevent concurrent writers.
The best checkpoint is reloaded and its validation predictions verified.
Trial configurations, histories, predictions, and fingerprints remain local
under `runs/systematic_v1/`.

The three seed models are combined with equal probability weights per architecture.
Threshold candidates 0.4, 0.45, 0.5, 0.55 and 0.6 are compared on validation only.
Configurations, checkpoint hashes, thresholds, and architecture selection are
sealed in `selection_lock.json` before test classification is allowed.
Final evaluation reports confusion matrices, accuracy, precision, recall, F1,
BCE, detection coverage, and a group-bootstrap accuracy interval. It also reports
correct predictions divided by all 400 original test images, counting detection
failures as unsuccessful cases. No settings are retuned from final test results.

After the study completes, export the reviewable result tables and figures:

```powershell
.venv\Scripts\python.exe summarize_study.py
```

Exports in `experiments/systematic_v1/` include the protocol, selected settings,
seed-level metrics, every candidate's configuration and score, test confusion
matrices, and accuracy plots. Pretrained weight hashes are checked against the
official checkpoint filename prefixes during export.

Run prediction from an original color image using the selected seed ensemble:

```powershell
.venv\Scripts\python.exe study_inference.py --image data/genki4k/files/file0003.jpg
```

Use `--architecture` to choose a particular study architecture or `--device cpu`
for CPU inference. The helper loads the sealed selection, verifies each checkpoint
hash, detects faces with YuNet, applies the selected preprocessing, averages the
three seed probabilities, and uses the validation-selected threshold.
The new study models accept float tensors in [0, 1] and perform normalization
inside the model. `study_inference.predict_face` prepares this input directly
from an OpenCV BGR frame and one YuNet face detection.

### Completed systematic study

The study completed 120 distinct trial records: 100 screening runs and 20
full-training-data runs, including seed replications. ResNet18 was selected
on validation before test classification. The following results use equal
probability ensembles of the three training seeds and thresholds fixed on
validation before evaluating test images:

| Architecture | Validation ensemble accuracy | Test accuracy | Test F1 | Correct / all 400 original test images |
| --- | ---: | ---: | ---: | ---: |
| Custom CNN | 93.08% | 94.62% | 95.01% | 92.25% |
| MobileNetV3-Small | 95.38% | 93.08% | 93.62% | 90.75% |
| EfficientNet-B0 | 96.92% | **95.64%** | **95.98%** | **93.25%** |
| ResNet18 | **97.18%** | 95.13% | 95.44% | 92.75% |

Classifier test metrics use the same 390 detected faces. Detection coverage is
390/400 = 97.5%. The final column counts the ten detection failures as
unsuccessful cases. EfficientNet has the highest observed test accuracy by
two images over ResNet. Their group-bootstrap intervals overlap substantially,
so this result does not establish a definitive architecture ranking.
The validation-selected architecture stays recorded as ResNet18.

| Architecture | Selected source preprocessing | Trainable feature scope |
| --- | --- | --- |
| Custom CNN | Grayscale 160, eye distance 0.40, CLAHE | All custom CNN layers |
| MobileNetV3-Small | RGB 224, eye distance/y 0.36 | All pretrained feature layers |
| EfficientNet-B0 | Grayscale 224, eye y 0.40, gamma 0.8 | All pretrained feature layers |
| ResNet18 | Grayscale 224, eye y 0.40, mild Gaussian denoising | layer3 and layer4, with training-only BatchNorm updates |

Every selected configuration uses eye alignment. Learning rates, dropout,
weight decay, augmentation, thresholds, best epochs, and checkpoint paths are
preserved in [the exported results](experiments/systematic_v1/results.json).
All candidate settings and validation scores are in
[all_trials.csv](experiments/systematic_v1/all_trials.csv).
The exported protocol records environment, input hashes, audit findings,
search budgets, and the selection rules.

![Validation and test accuracy](experiments/systematic_v1/accuracy_comparison.png)

![Test confusion matrices](experiments/systematic_v1/test_confusion_matrices.png)

The audit corrected cross-partition duplicate exposure in the earlier image-level
split. Historical validation results use a different development subset and
selection rule. Comparison within the new study uses the audited split.
The search is finite and staged. Identity grouping remains approximate because
ground-truth person identifiers are unavailable.
