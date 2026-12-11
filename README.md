# Smile Detection

Smile detection with a custom CNN and ImageNet-pretrained classifiers,
including audited GENKI-4K experiments and video/webcam inference.

## Contents

- [Video and webcam demo](#video-and-webcam-demo)
- [Dataset preparation](#prepare-genki-4k)
- [Systematic study](#systematic-study-with-leakage-controls)
- [Final results](#completed-systematic-study)
- [Detailed experiment report](#detailed-experiment-report)

## Video and webcam demo

Run from the repository root with the local sealed study checkpoints available:

```powershell
.venv\Scripts\python.exe video_demo.py --camera 0 --display
.venv\Scripts\python.exe video_demo.py --video "D:\path\clip.mp4" --display --output runs/demo/annotated.mp4 --log runs/demo/predictions.csv
.venv\Scripts\python.exe video_demo.py --video "D:\path\clip.mp4" --output runs/demo/headless.mp4 --device cpu
```

The default is the ResNet18 three-seed ensemble selected on validation, with
threshold 0.55 and its exact recorded preprocessing. `--architecture` selects
another sealed study architecture. Every detected face is classified independently;
no-face frames and invalid landmarks are handled explicitly. Overlays show Smile,
No smile, or Unclassified and the model score. `--max-frames` limits a run.
Q or Escape exits the preview. Outputs must use fresh filenames; source videos
are never overwritten. MP4/AVI output is silent, with all processed frames and
the input's nominal FPS (25 FPS fallback). Camera timestamps are wall-clock;
saved camera playback uses the camera's nominal FPS, so playback duration may
differ when processing is slower. Processing FPS is throughput, not accuracy.
Video-file CSV timestamps use frame index / nominal FPS and assume constant FPS.
CSV logs record each face observation, or a no-face row, with box, score,
threshold and prediction. There is no identity tracking or temporal smoothing.
No model parameters, thresholds or test results are changed by the demo.

The unit checks run with `.venv\Scripts\python.exe -m unittest test_video_demo`.
A synthetic clip made from dataset images only verifies the software path
and does not measure video generalization.

Verified locally: both annotation unit tests passed (no-face, multiple faces,
invalid landmarks, threshold boundary behavior, and preservation of inference
input pixels). A four-frame MJPEG clip built from one training image plus blank
frames was processed with the actual sealed ResNet ensemble and YuNet. The saved
MP4 decoded back to four frames, with detected-face counts 0, 1, 2, 0; CSV rows
matched the video. The multiple-face overlay was visually inspected. Local
artifacts are in `runs/video_smoke/`. This is a technical integration check;
real webcam hardware, live preview, and independent video accuracy have not
been verified in this run.

See the [detailed experiment report](#detailed-experiment-report) for all 120
trial records and selected configurations. Historical sections describe the initial
experiments; the completed systematic study reports the final audited results.
Test evaluation is complete.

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
describe the model-selection subset. This historical run did not evaluate test; the audited study below reports final test results.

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
view from out-of-plane head rotation. This historical run did not evaluate test; see the completed audited study below.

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
final test results are reported separately in the completed audited study below.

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

## Detailed experiment report

This report documents the best configurations observed within a finite, staged
search. It does not claim a global optimum. Numeric results are taken directly
from the exported experiment records.

### Experiment history and data audit

Initial experiments covered the custom CNN, a frozen MobileNet backbone, eye
alignment, EfficientNet/ResNet fine-tuning, and an ensemble of different
architectures. Their validation results used 395 images and remain documented
above as historical results. An audit subsequently identified five cross-partition
exact-duplicate pairs and additional similarity candidates. The final study
quarantined 109 development images and trained fresh models from random
initialization or official ImageNet weights. Historical and final scores are not
directly comparable because the development set and selection rule changed.

The original split was assigned before image preprocessing. The audited usable
sets contain 3,021 training, 390 validation and 390 test images. All 400 original
test members were retained, including ten face-detection failures. Original RGB
images were preserved. Deterministic preprocessing is shared across splits and
inference; random augmentation is restricted to training.

### Search space

| Factor | Evaluated options |
| --- | --- |
| Architecture | Custom CNN, MobileNetV3-Small, EfficientNet-B0, ResNet18 |
| Color and resolution | Grayscale or RGB; 96, 160, 224 pixels |
| Face geometry | Eye alignment or square crops; crop margins 0.06, 0.12, 0.20 |
| Eye targets | Relative horizontal distance 0.30, 0.36, 0.40; relative height 0.32, 0.36, 0.40 |
| Contrast and illumination | Unmodified, CLAHE, gamma 0.8 or 1.2 |
| Smoothing | None or Gaussian kernel 3, sigma 0.5 |
| Augmentation | None; basic horizontal flips and brightness; strong augmentation adds rotation, contrast, saturation and random blur |
| Pretrained learning rates | Backbone: 1e-5, 3e-5, 1e-4; head: 1e-4, 3e-4, 1e-3 |
| Custom CNN learning rates | 3e-4, 1e-3, 3e-3 |
| Regularization | Weight decay: 1e-5, 1e-4, 1e-3; dropout: 0.2, 0.4, 0.5 |
| Training configuration | Logical batch 16 or 32; direct head or hidden width 128; trainable feature scope; fixed or updated BatchNorm statistics |
| Replication | Seeds 42, 17, 73 for the selected configuration of each architecture |
| Decision threshold | 0.40, 0.45, 0.50, 0.55, 0.60, selected on validation only |

The search did not evaluate the Cartesian product of these options. Each
preprocessing stage carried its winner into the next stage. Training parameters
were tested in six predefined joint configurations alongside the current setup.
Consequently, results compare complete configurations and do not isolate the
causal effect of individual factors or all interactions.

### Search budget and selection

1. **Screening:** 100 distinct configurations, four epochs each on a fixed,
   class-stratified 35% training subset. Validation always uses the complete set.
2. **Promotion:** three candidates per architecture restart on the full training
   set for up to 12 epochs. The best two continue to at most 30 epochs, with
   early-stopping patience 7.
3. **Replication:** the winning configuration is trained with three seeds. There
   are 20 unique full-training-data records, including replications. Extending an
   existing run to a larger epoch budget does not create another trial record.
4. **Checkpoint selection:** maximum validation accuracy, with minimum BCE as
   tie-breaker. Training uses AdamW, two head-only warmup epochs for pretrained
   networks, and cosine learning-rate decay.
5. **Final selection:** average the three seed probabilities per architecture and
   select thresholds on validation. Configurations, checkpoint hashes, thresholds,
   and architecture choice are sealed before test evaluation. ResNet18 was
   selected by validation. Test results are not used for subsequent tuning.

### Final metrics

Each row uses the three-seed ensemble for that architecture and its
validation-selected threshold.


| Architecture | Validation accuracy | Test accuracy | Test F1 | Precision | Recall | Test accuracy 95% CI | Correct / all 400 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Custom CNN | 93.08% | 94.62% | 95.01% | 95.69% | 94.34% | 92.27% - 96.68% | 369/400 (92.25%) |
| MobileNetV3-Small | 95.38% | 93.08% | 93.62% | 93.84% | 93.40% | 90.33% - 95.41% | 363/400 (90.75%) |
| EfficientNet-B0 | 96.92% | 95.64% | 95.98% | 96.21% | 95.75% | 93.59% - 97.44% | 373/400 (93.25%) |
| ResNet18 | 97.18% | 95.13% | 95.44% | 97.07% | 93.87% | 92.87% - 97.18% | 371/400 (92.75%) |


Test classification metrics use the same 390 detected faces. Detection coverage
is 97.5%. The final column counts ten detection failures as unsuccessful cases.
Confidence intervals use 2,000 group-bootstrap samples. EfficientNet classified
two more test images correctly than ResNet; overlapping intervals do not establish
definitive superiority. The validation-selected architecture remains ResNet18.

### Selected configurations and seed results


#### Custom CNN


| Parameter | Selected value |
| --- | --- |
| Color / resolution | gray / 160 x 160 |
| Alignment / eye distance / eye height | True / 0.4 / 0.36 |
| CLAHE / gamma / Gaussian | True / 1.0 / False |
| Augmentation | basic |
| Backbone LR / head LR | 0.001 / 0.001 |
| Weight decay / dropout | 1e-05 / 0.5 |
| Batch / hidden width | 16 / 128 |
| Trainable scope / update BN | all / False |
| Threshold | 0.5 |

| Seed | Best epoch | Completed epochs | Validation accuracy | Validation F1 | Validation BCE |
| --- | --- | --- | --- | --- | --- |
| 42 | 9 | 16 | 92.82% | 93.40% | 0.19417 |
| 17 | 16 | 23 | 92.56% | 93.24% | 0.20899 |
| 73 | 24 | 30 | 94.36% | 94.69% | 0.20219 |

#### MobileNetV3-Small


| Parameter | Selected value |
| --- | --- |
| Color / resolution | rgb / 224 x 224 |
| Alignment / eye distance / eye height | True / 0.36 / 0.36 |
| CLAHE / gamma / Gaussian | False / 1.0 / False |
| Augmentation | basic |
| Backbone LR / head LR | 3e-05 / 0.0003 |
| Weight decay / dropout | 0.0001 / 0.2 |
| Batch / hidden width | 16 / 128 |
| Trainable scope / update BN | all / False |
| Threshold | 0.45 |

| Seed | Best epoch | Completed epochs | Validation accuracy | Validation F1 | Validation BCE |
| --- | --- | --- | --- | --- | --- |
| 42 | 5 | 12 | 94.36% | 94.63% | 0.14573 |
| 17 | 5 | 12 | 94.87% | 95.22% | 0.14376 |
| 73 | 5 | 12 | 94.62% | 95.06% | 0.14486 |

#### EfficientNet-B0


| Parameter | Selected value |
| --- | --- |
| Color / resolution | gray / 224 x 224 |
| Alignment / eye distance / eye height | True / 0.36 / 0.4 |
| CLAHE / gamma / Gaussian | False / 0.8 / False |
| Augmentation | none |
| Backbone LR / head LR | 3e-05 / 0.0003 |
| Weight decay / dropout | 0.0001 / 0.2 |
| Batch / hidden width | 16 / 128 |
| Trainable scope / update BN | all / False |
| Threshold | 0.4 |

| Seed | Best epoch | Completed epochs | Validation accuracy | Validation F1 | Validation BCE |
| --- | --- | --- | --- | --- | --- |
| 42 | 6 | 13 | 96.15% | 96.45% | 0.12950 |
| 17 | 9 | 16 | 95.90% | 96.17% | 0.14872 |
| 73 | 5 | 12 | 96.41% | 96.67% | 0.13358 |

#### ResNet18


| Parameter | Selected value |
| --- | --- |
| Color / resolution | gray / 224 x 224 |
| Alignment / eye distance / eye height | True / 0.36 / 0.4 |
| CLAHE / gamma / Gaussian | False / 1.0 / True |
| Augmentation | basic |
| Backbone LR / head LR | 0.0001 / 0.0003 |
| Weight decay / dropout | 0.001 / 0.2 |
| Batch / hidden width | 16 / 128 |
| Trainable scope / update BN | last2 / True |
| Threshold | 0.55 |

| Seed | Best epoch | Completed epochs | Validation accuracy | Validation F1 | Validation BCE |
| --- | --- | --- | --- | --- | --- |
| 42 | 13 | 20 | 96.67% | 96.91% | 0.21713 |
| 17 | 22 | 29 | 96.41% | 96.68% | 0.21340 |
| 73 | 16 | 23 | 96.67% | 96.91% | 0.18776 |

### Result artifacts

- [all_trials.csv](experiments/systematic_v1/all_trials.csv): every candidate's
  settings, selected epoch, completed epochs and validation metrics.
- [results.json](experiments/systematic_v1/results.json): selected configurations,
  seed metrics, checkpoint paths and hashes, and test results.
- [protocol.json](experiments/systematic_v1/protocol.json): search rules, environment
  details, data audit and fingerprints.
- [summary.csv](experiments/systematic_v1/summary.csv): architecture-level results.

Local trial artifacts under `runs/systematic_v1/trials/<id>/` include `config.json`,
`history.csv`, `summary.json`, `best.pt`, `last.pt` and
`validation_predictions.npz`. Full-data runs also have `learning_curves.png`.
Raw data, caches and checkpoint files are excluded from Git; exported tables and
figures are tracked. Running inference requires the local data utilities and
selected checkpoints; cloning the repository alone does not include model weights.

### Complete trial inventory

The following tables are generated from saved trial records. Scores belong to
the best checkpoint of each trial, evaluated on validation with threshold 0.5.
They differ from the final calibrated three-seed ensemble results. Screening
(35% training data, four epochs) and full-data (100%) runs have different budgets
and should not be treated as controlled comparisons of final model quality.

Column notation:

- **Train%/Seed:** training fraction and random seed.
- **Input:** color mode / resolution.
- **View:** `A:distance/height` for aligned eyes; `C:margin` for square crops.
- **Photo:** CLAHE / gamma / Gaussian smoothing.
- **Aug:** augmentation policy.
- **LR:** backbone / head learning rates.
- **Reg:** weight decay / dropout / logical batch size.
- **Train:** trainable scope / update BatchNorm statistics / head hidden width.
  Hidden width 0 means a direct linear head. The custom CNN always uses `all`
  and has no BatchNorm layers. `head` freezes the pretrained backbone;
  `last` and `last2` open architecture-specific final feature blocks; `all`
  opens the complete backbone after warmup.
- **Epoch:** best / completed epochs.

Grayscale pretrained inputs are repeated across three channels and normalized
with fixed ImageNet statistics. The custom CNN uses fixed mean and standard
deviation 0.5. Physical microbatches are at most 16, with gradient accumulation
for larger logical batches.


#### Custom CNN: all trials

30 records: 25 screening and 5 full-data runs.


| Trial ID | Train%/Seed | Input | View | Photo | Aug | LR backbone/head | Reg | Train | Epoch | Val Acc | Val F1 | Val BCE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `scratch_cnn_fa8c66a4969b` | 35%/42 | gray/160 | A:0.4/0.36 | True/1.0/False | basic | 0.001/0.001 | 1e-05/0.5/16 | all/False/128 | 4/4 | 85.90% | 86.01% | 0.35596 |
| `scratch_cnn_9cfc88c1176f` | 35%/42 | gray/160 | A:0.4/0.36 | True/1.0/False | basic | 0.001/0.001 | 0.0001/0.4/32 | all/False/128 | 3/4 | 85.90% | 86.75% | 0.37755 |
| `scratch_cnn_2de2c9790730` | 35%/42 | gray/160 | A:0.4/0.36 | True/1.0/False | none | 0.001/0.001 | 0.0001/0.4/32 | all/False/128 | 4/4 | 85.13% | 85.43% | 0.33755 |
| `scratch_cnn_05c264b46f2f` | 35%/42 | gray/160 | A:0.4/0.36 | True/1.0/False | basic | 0.003/0.003 | 0.001/0.2/16 | all/False/128 | 3/4 | 85.13% | 84.74% | 0.38186 |
| `scratch_cnn_0ddaf0471df6` | 35%/42 | gray/160 | A:0.4/0.36 | True/1.0/False | strong | 0.001/0.001 | 0.0001/0.4/32 | all/False/128 | 4/4 | 82.31% | 81.10% | 0.41782 |
| `scratch_cnn_bd8370a022c6` | 35%/42 | gray/160 | A:0.4/0.36 | True/1.0/False | basic | 0.001/0.001 | 1e-05/0.5/32 | all/False/128 | 3/4 | 81.79% | 81.17% | 0.45805 |
| `scratch_cnn_c26e4b85dd91` | 35%/42 | gray/160 | A:0.4/0.36 | True/1.0/False | basic | 0.0003/0.0003 | 0.0001/0.2/16 | all/False/128 | 3/4 | 78.97% | 80.93% | 0.48794 |
| `scratch_cnn_5f0c01b217e6` | 35%/42 | gray/160 | A:0.4/0.36 | False/1.0/True | basic | 0.001/0.001 | 0.0001/0.4/32 | all/False/128 | 4/4 | 78.97% | 79.90% | 0.54471 |
| `scratch_cnn_fff00a430ff4` | 35%/42 | gray/160 | A:0.4/0.36 | False/1.0/False | basic | 0.001/0.001 | 0.0001/0.4/32 | all/False/128 | 4/4 | 77.18% | 80.53% | 0.56934 |
| `scratch_cnn_e034698c9cd5` | 35%/42 | gray/160 | A:0.4/0.36 | False/1.2/False | basic | 0.001/0.001 | 0.0001/0.4/32 | all/False/128 | 4/4 | 76.92% | 75.81% | 0.54567 |
| `scratch_cnn_159215550bbb` | 35%/42 | gray/160 | A:0.36/0.36 | False/1.0/False | basic | 0.001/0.001 | 0.0001/0.4/32 | all/False/128 | 4/4 | 76.41% | 79.46% | 0.57509 |
| `scratch_cnn_d9fb8cbbdec5` | 35%/42 | gray/160 | A:0.36/0.4 | False/1.0/False | basic | 0.001/0.001 | 0.0001/0.4/32 | all/False/128 | 4/4 | 74.87% | 77.31% | 0.60122 |
| `scratch_cnn_af88a67a8172` | 35%/42 | gray/160 | A:0.4/0.36 | True/1.0/False | basic | 0.0003/0.0003 | 0.0001/0.4/32 | all/False/128 | 4/4 | 74.36% | 75.12% | 0.54657 |
| `scratch_cnn_73d71da92db1` | 35%/42 | gray/160 | A:0.36/0.32 | False/1.0/False | basic | 0.001/0.001 | 0.0001/0.4/32 | all/False/128 | 4/4 | 73.33% | 74.88% | 0.60325 |
| `scratch_cnn_fa9b2af921c8` | 35%/42 | gray/96 | A:0.36/0.36 | False/1.0/False | basic | 0.001/0.001 | 0.0001/0.4/32 | all/False/128 | 4/4 | 72.82% | 77.54% | 0.59459 |
| `scratch_cnn_3432dfa78e4b` | 35%/42 | rgb/96 | A:0.36/0.36 | False/1.0/False | basic | 0.001/0.001 | 0.0001/0.4/32 | all/False/128 | 4/4 | 71.79% | 78.00% | 0.60730 |
| `scratch_cnn_367aaf7d55a7` | 35%/42 | gray/160 | A:0.3/0.36 | False/1.0/False | basic | 0.001/0.001 | 0.0001/0.4/32 | all/False/128 | 4/4 | 71.28% | 76.37% | 0.62567 |
| `scratch_cnn_3e91d9397ea5` | 35%/42 | gray/224 | A:0.36/0.36 | False/1.0/False | basic | 0.001/0.001 | 0.0001/0.4/32 | all/False/128 | 4/4 | 71.03% | 77.17% | 0.60099 |
| `scratch_cnn_106b42be9365` | 35%/42 | gray/160 | A:0.4/0.36 | False/0.8/False | basic | 0.001/0.001 | 0.0001/0.4/32 | all/False/128 | 4/4 | 69.49% | 72.13% | 0.61946 |
| `scratch_cnn_fad7ff131eaf` | 35%/42 | rgb/160 | A:0.36/0.36 | False/1.0/False | basic | 0.001/0.001 | 0.0001/0.4/32 | all/False/128 | 4/4 | 68.21% | 72.69% | 0.61142 |
| `scratch_cnn_754055468e18` | 35%/42 | gray/160 | A:0.4/0.36 | True/1.0/False | basic | 0.003/0.003 | 0.001/0.4/32 | all/False/128 | 4/4 | 67.69% | 61.35% | 0.60230 |
| `scratch_cnn_520a765651e9` | 35%/42 | rgb/224 | A:0.36/0.36 | False/1.0/False | basic | 0.001/0.001 | 0.0001/0.4/32 | all/False/128 | 4/4 | 66.67% | 71.24% | 0.63135 |
| `scratch_cnn_feedd13e6442` | 35%/42 | gray/160 | C:0.2 | False/1.0/False | basic | 0.001/0.001 | 0.0001/0.4/32 | all/False/128 | 2/4 | 66.15% | 73.49% | 0.66305 |
| `scratch_cnn_77b6ef5b6902` | 35%/42 | gray/160 | C:0.06 | False/1.0/False | basic | 0.001/0.001 | 0.0001/0.4/32 | all/False/128 | 3/4 | 65.64% | 73.83% | 0.65439 |
| `scratch_cnn_be1cdb86d586` | 35%/42 | gray/160 | C:0.12 | False/1.0/False | basic | 0.001/0.001 | 0.0001/0.4/32 | all/False/128 | 3/4 | 64.36% | 73.11% | 0.65850 |
| `scratch_cnn_b6e6b724af04` | 100%/73 | gray/160 | A:0.4/0.36 | True/1.0/False | basic | 0.001/0.001 | 1e-05/0.5/16 | all/False/128 | 24/30 | 94.36% | 94.69% | 0.20219 |
| `scratch_cnn_110a169a415e` | 100%/42 | gray/160 | A:0.4/0.36 | True/1.0/False | basic | 0.001/0.001 | 1e-05/0.5/16 | all/False/128 | 9/16 | 92.82% | 93.40% | 0.19417 |
| `scratch_cnn_e14ece1efa49` | 100%/42 | gray/160 | A:0.4/0.36 | True/1.0/False | none | 0.001/0.001 | 0.0001/0.4/32 | all/False/128 | 9/16 | 92.82% | 93.43% | 0.20050 |
| `scratch_cnn_775c61e8e6f3` | 100%/17 | gray/160 | A:0.4/0.36 | True/1.0/False | basic | 0.001/0.001 | 1e-05/0.5/16 | all/False/128 | 16/23 | 92.56% | 93.24% | 0.20899 |
| `scratch_cnn_07a874cd35de` | 100%/42 | gray/160 | A:0.4/0.36 | True/1.0/False | basic | 0.001/0.001 | 0.0001/0.4/32 | all/False/128 | 11/12 | 92.31% | 92.96% | 0.19738 |

#### MobileNetV3-Small: all trials

30 records: 25 screening and 5 full-data runs.


| Trial ID | Train%/Seed | Input | View | Photo | Aug | LR backbone/head | Reg | Train | Epoch | Val Acc | Val F1 | Val BCE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `mobilenet_v3_small_c0d9bd6fedac` | 35%/42 | rgb/224 | A:0.36/0.36 | False/1.0/False | basic | 0.0001/0.0003 | 0.001/0.2/16 | last2/True/128 | 4/4 | 89.23% | 90.41% | 0.23410 |
| `mobilenet_v3_small_e95d16c19f69` | 35%/42 | rgb/224 | A:0.36/0.36 | False/1.0/False | basic | 3e-05/0.0003 | 0.0001/0.2/16 | all/False/128 | 4/4 | 88.97% | 90.34% | 0.25970 |
| `mobilenet_v3_small_4ce84dace11e` | 35%/42 | rgb/224 | A:0.36/0.36 | False/1.0/False | basic | 0.0001/0.001 | 0.0001/0.4/32 | last/False/128 | 4/4 | 87.69% | 88.06% | 0.33237 |
| `mobilenet_v3_small_b5095f599ab7` | 35%/42 | rgb/224 | A:0.36/0.36 | False/1.0/False | none | 0.0001/0.001 | 0.0001/0.4/32 | last/False/128 | 4/4 | 87.44% | 87.66% | 0.32031 |
| `mobilenet_v3_small_8757263aa4aa` | 35%/42 | rgb/160 | A:0.36/0.36 | False/1.0/False | basic | 0.0001/0.001 | 0.0001/0.4/32 | last/False/128 | 4/4 | 87.44% | 88.08% | 0.32316 |
| `mobilenet_v3_small_06616b9fa7e0` | 35%/42 | rgb/224 | A:0.36/0.4 | False/1.0/False | basic | 0.0001/0.001 | 0.0001/0.4/32 | last/False/128 | 4/4 | 87.18% | 88.32% | 0.32200 |
| `mobilenet_v3_small_27375c87fa13` | 35%/42 | rgb/224 | A:0.36/0.36 | False/1.0/False | strong | 0.0001/0.001 | 0.0001/0.4/32 | last/False/128 | 4/4 | 87.18% | 87.98% | 0.33353 |
| `mobilenet_v3_small_aa90acf60758` | 35%/42 | rgb/224 | A:0.36/0.36 | False/0.8/False | basic | 0.0001/0.001 | 0.0001/0.4/32 | last/False/128 | 4/4 | 87.18% | 87.50% | 0.33726 |
| `mobilenet_v3_small_2273b01255fa` | 35%/42 | rgb/224 | A:0.4/0.36 | False/1.0/False | basic | 0.0001/0.001 | 0.0001/0.4/32 | last/False/128 | 4/4 | 86.92% | 87.71% | 0.31543 |
| `mobilenet_v3_small_b8b8da5fd43c` | 35%/42 | rgb/224 | A:0.36/0.36 | False/1.0/True | basic | 0.0001/0.001 | 0.0001/0.4/32 | last/False/128 | 4/4 | 86.92% | 87.41% | 0.32840 |
| `mobilenet_v3_small_d9b3732086a3` | 35%/42 | rgb/224 | A:0.36/0.36 | False/1.2/False | basic | 0.0001/0.001 | 0.0001/0.4/32 | last/False/128 | 4/4 | 86.67% | 87.19% | 0.32822 |
| `mobilenet_v3_small_81bd411abae0` | 35%/42 | gray/160 | A:0.36/0.36 | False/1.0/False | basic | 0.0001/0.001 | 0.0001/0.4/32 | last/False/128 | 4/4 | 86.67% | 87.44% | 0.33219 |
| `mobilenet_v3_small_f277d3830f59` | 35%/42 | rgb/224 | A:0.36/0.36 | True/1.0/False | basic | 0.0001/0.001 | 0.0001/0.4/32 | last/False/128 | 4/4 | 86.67% | 87.13% | 0.34645 |
| `mobilenet_v3_small_5d1a671af292` | 35%/42 | rgb/224 | A:0.36/0.36 | False/1.0/False | basic | 1e-05/0.001 | 0.001/0.4/32 | all/False/128 | 4/4 | 86.15% | 86.83% | 0.35012 |
| `mobilenet_v3_small_c64cdd067541` | 35%/42 | gray/224 | A:0.36/0.36 | False/1.0/False | basic | 0.0001/0.001 | 0.0001/0.4/32 | last/False/128 | 4/4 | 85.64% | 86.21% | 0.33630 |
| `mobilenet_v3_small_69bc62f9fc50` | 35%/42 | rgb/224 | A:0.36/0.32 | False/1.0/False | basic | 0.0001/0.001 | 0.0001/0.4/32 | last/False/128 | 4/4 | 85.38% | 86.20% | 0.34781 |
| `mobilenet_v3_small_67daaf2ac50c` | 35%/42 | rgb/224 | C:0.06 | False/1.0/False | basic | 0.0001/0.001 | 0.0001/0.4/32 | last/False/128 | 4/4 | 84.36% | 85.91% | 0.36859 |
| `mobilenet_v3_small_f446e84ea197` | 35%/42 | rgb/224 | A:0.3/0.36 | False/1.0/False | basic | 0.0001/0.001 | 0.0001/0.4/32 | last/False/128 | 4/4 | 83.85% | 85.11% | 0.37030 |
| `mobilenet_v3_small_6666a090d149` | 35%/42 | rgb/224 | C:0.12 | False/1.0/False | basic | 0.0001/0.001 | 0.0001/0.4/32 | last/False/128 | 4/4 | 81.79% | 83.37% | 0.41852 |
| `mobilenet_v3_small_b3dd45a18ad3` | 35%/42 | rgb/96 | A:0.36/0.36 | False/1.0/False | basic | 0.0001/0.001 | 0.0001/0.4/32 | last/False/128 | 4/4 | 81.28% | 82.15% | 0.42797 |
| `mobilenet_v3_small_7edfe9ca80ba` | 35%/42 | gray/96 | A:0.36/0.36 | False/1.0/False | basic | 0.0001/0.001 | 0.0001/0.4/32 | last/False/128 | 4/4 | 81.03% | 82.38% | 0.38929 |
| `mobilenet_v3_small_96ab40854778` | 35%/42 | rgb/224 | A:0.36/0.36 | False/1.0/False | basic | 3e-05/0.001 | 0.0001/0.4/32 | last2/False/0 | 4/4 | 80.26% | 83.37% | 0.45024 |
| `mobilenet_v3_small_69b3fd81e76f` | 35%/42 | rgb/224 | C:0.2 | False/1.0/False | basic | 0.0001/0.001 | 0.0001/0.4/32 | last/False/128 | 4/4 | 77.95% | 80.00% | 0.45717 |
| `mobilenet_v3_small_ba654aa68f9b` | 35%/42 | rgb/224 | A:0.36/0.36 | False/1.0/False | basic | 0.0/0.0001 | 1e-05/0.5/16 | head/False/128 | 4/4 | 73.59% | 77.46% | 0.59502 |
| `mobilenet_v3_small_7a7bbf7a588d` | 35%/42 | rgb/224 | A:0.36/0.36 | False/1.0/False | basic | 1e-05/0.0001 | 1e-05/0.5/32 | all/True/0 | 2/4 | 58.21% | 65.10% | 0.68398 |
| `mobilenet_v3_small_a140bd5368ad` | 100%/17 | rgb/224 | A:0.36/0.36 | False/1.0/False | basic | 3e-05/0.0003 | 0.0001/0.2/16 | all/False/128 | 5/12 | 94.87% | 95.22% | 0.14376 |
| `mobilenet_v3_small_2d2d6daf8f98` | 100%/73 | rgb/224 | A:0.36/0.36 | False/1.0/False | basic | 3e-05/0.0003 | 0.0001/0.2/16 | all/False/128 | 5/12 | 94.62% | 95.06% | 0.14486 |
| `mobilenet_v3_small_5470d4e0df29` | 100%/42 | rgb/224 | A:0.36/0.36 | False/1.0/False | basic | 3e-05/0.0003 | 0.0001/0.2/16 | all/False/128 | 5/12 | 94.36% | 94.63% | 0.14573 |
| `mobilenet_v3_small_f237c8dfd9cd` | 100%/42 | rgb/224 | A:0.36/0.36 | False/1.0/False | basic | 0.0001/0.0003 | 0.001/0.2/16 | last2/True/128 | 4/11 | 94.36% | 94.86% | 0.15593 |
| `mobilenet_v3_small_ec6255f897b3` | 100%/42 | rgb/224 | A:0.36/0.36 | False/1.0/False | basic | 0.0001/0.001 | 0.0001/0.4/32 | last/False/128 | 10/12 | 94.10% | 94.43% | 0.18008 |

#### EfficientNet-B0: all trials

30 records: 25 screening and 5 full-data runs.


| Trial ID | Train%/Seed | Input | View | Photo | Aug | LR backbone/head | Reg | Train | Epoch | Val Acc | Val F1 | Val BCE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `efficientnet_b0_d42d461d1759` | 35%/42 | gray/224 | A:0.36/0.4 | False/0.8/False | none | 0.0001/0.0003 | 0.001/0.2/16 | last2/True/128 | 4/4 | 93.59% | 93.89% | 0.19035 |
| `efficientnet_b0_d7f706c3c0b5` | 35%/42 | gray/224 | A:0.36/0.4 | False/0.8/False | none | 3e-05/0.0003 | 0.0001/0.2/16 | all/False/128 | 4/4 | 92.82% | 93.33% | 0.19704 |
| `efficientnet_b0_c8000e4319b6` | 35%/42 | gray/224 | A:0.36/0.4 | False/0.8/False | none | 3e-05/0.001 | 0.0001/0.4/32 | last2/False/0 | 4/4 | 90.51% | 91.21% | 0.22741 |
| `efficientnet_b0_a3f70adaafd6` | 35%/42 | gray/224 | A:0.36/0.4 | False/0.8/False | none | 1e-05/0.001 | 0.001/0.4/32 | all/False/128 | 4/4 | 86.67% | 88.29% | 0.29638 |
| `efficientnet_b0_793e80aa28a1` | 35%/42 | gray/224 | A:0.36/0.4 | False/0.8/False | none | 0.0001/0.001 | 0.0001/0.4/32 | last/False/0 | 4/4 | 85.90% | 87.12% | 0.33336 |
| `efficientnet_b0_c6ccbc465704` | 35%/42 | gray/224 | A:0.36/0.4 | False/0.8/False | basic | 0.0001/0.001 | 0.0001/0.4/32 | last/False/0 | 4/4 | 85.38% | 87.64% | 0.36367 |
| `efficientnet_b0_39b37cc12035` | 35%/42 | gray/224 | A:0.36/0.4 | False/0.8/False | strong | 0.0001/0.001 | 0.0001/0.4/32 | last/False/0 | 4/4 | 85.13% | 87.45% | 0.36576 |
| `efficientnet_b0_a11b09cf395e` | 35%/42 | gray/224 | A:0.36/0.4 | False/1.0/True | basic | 0.0001/0.001 | 0.0001/0.4/32 | last/False/0 | 4/4 | 84.87% | 87.20% | 0.35265 |
| `efficientnet_b0_f974501e121a` | 35%/42 | gray/224 | A:0.36/0.4 | False/1.0/False | basic | 0.0001/0.001 | 0.0001/0.4/32 | last/False/0 | 4/4 | 84.87% | 87.20% | 0.35751 |
| `efficientnet_b0_a642c7863852` | 35%/42 | gray/224 | A:0.36/0.36 | False/1.0/False | basic | 0.0001/0.001 | 0.0001/0.4/32 | last/False/0 | 4/4 | 84.62% | 86.96% | 0.36645 |
| `efficientnet_b0_cd9ddb282e42` | 35%/42 | gray/224 | A:0.36/0.4 | False/1.2/False | basic | 0.0001/0.001 | 0.0001/0.4/32 | last/False/0 | 4/4 | 84.36% | 86.77% | 0.35255 |
| `efficientnet_b0_0dd613845a36` | 35%/42 | rgb/224 | A:0.36/0.36 | False/1.0/False | basic | 0.0001/0.001 | 0.0001/0.4/32 | last/False/0 | 4/4 | 84.10% | 86.16% | 0.35799 |
| `efficientnet_b0_5e3ef5be9bcc` | 35%/42 | gray/224 | A:0.4/0.36 | False/1.0/False | basic | 0.0001/0.001 | 0.0001/0.4/32 | last/False/0 | 4/4 | 84.10% | 86.92% | 0.36255 |
| `efficientnet_b0_8e1990a1e2bd` | 35%/42 | gray/224 | A:0.36/0.4 | True/1.0/False | basic | 0.0001/0.001 | 0.0001/0.4/32 | last/False/0 | 4/4 | 83.59% | 86.09% | 0.37271 |
| `efficientnet_b0_35775f4ab4db` | 35%/42 | gray/224 | A:0.3/0.36 | False/1.0/False | basic | 0.0001/0.001 | 0.0001/0.4/32 | last/False/0 | 4/4 | 82.82% | 85.34% | 0.37711 |
| `efficientnet_b0_983e38586433` | 35%/42 | rgb/160 | A:0.36/0.36 | False/1.0/False | basic | 0.0001/0.001 | 0.0001/0.4/32 | last/False/0 | 4/4 | 82.56% | 84.62% | 0.37101 |
| `efficientnet_b0_9926eefa758b` | 35%/42 | gray/224 | A:0.36/0.32 | False/1.0/False | basic | 0.0001/0.001 | 0.0001/0.4/32 | last/False/0 | 4/4 | 82.05% | 85.29% | 0.38941 |
| `efficientnet_b0_65a56b4cf539` | 35%/42 | gray/224 | C:0.06 | False/1.0/False | basic | 0.0001/0.001 | 0.0001/0.4/32 | last/False/0 | 4/4 | 81.54% | 84.48% | 0.41383 |
| `efficientnet_b0_21ccb0d731ca` | 35%/42 | gray/96 | A:0.36/0.36 | False/1.0/False | basic | 0.0001/0.001 | 0.0001/0.4/32 | last/False/0 | 3/4 | 81.54% | 84.00% | 0.42480 |
| `efficientnet_b0_6223f10f5fe1` | 35%/42 | gray/160 | A:0.36/0.36 | False/1.0/False | basic | 0.0001/0.001 | 0.0001/0.4/32 | last/False/0 | 3/4 | 81.28% | 83.22% | 0.40137 |
| `efficientnet_b0_90d9e987c3d2` | 35%/42 | rgb/96 | A:0.36/0.36 | False/1.0/False | basic | 0.0001/0.001 | 0.0001/0.4/32 | last/False/0 | 4/4 | 79.49% | 81.57% | 0.42720 |
| `efficientnet_b0_1b12ad4e5bfb` | 35%/42 | gray/224 | A:0.36/0.4 | False/0.8/False | none | 0.0/0.0001 | 1e-05/0.5/16 | head/False/128 | 4/4 | 79.49% | 81.82% | 0.51892 |
| `efficientnet_b0_4494ebe58a5a` | 35%/42 | gray/224 | C:0.2 | False/1.0/False | basic | 0.0001/0.001 | 0.0001/0.4/32 | last/False/0 | 4/4 | 77.95% | 81.62% | 0.44098 |
| `efficientnet_b0_8f9c46323e97` | 35%/42 | gray/224 | C:0.12 | False/1.0/False | basic | 0.0001/0.001 | 0.0001/0.4/32 | last/False/0 | 3/4 | 77.69% | 80.96% | 0.46790 |
| `efficientnet_b0_63b25170c8d0` | 35%/42 | gray/224 | A:0.36/0.4 | False/0.8/False | none | 1e-05/0.0001 | 1e-05/0.5/32 | all/True/0 | 4/4 | 68.97% | 74.95% | 0.65510 |
| `efficientnet_b0_52fae6bc35c6` | 100%/73 | gray/224 | A:0.36/0.4 | False/0.8/False | none | 3e-05/0.0003 | 0.0001/0.2/16 | all/False/128 | 5/12 | 96.41% | 96.67% | 0.13358 |
| `efficientnet_b0_1d3729629533` | 100%/42 | gray/224 | A:0.36/0.4 | False/0.8/False | none | 3e-05/0.0003 | 0.0001/0.2/16 | all/False/128 | 6/13 | 96.15% | 96.45% | 0.12950 |
| `efficientnet_b0_343deb100016` | 100%/42 | gray/224 | A:0.36/0.4 | False/0.8/False | none | 0.0001/0.0003 | 0.001/0.2/16 | last2/True/128 | 4/11 | 95.90% | 96.14% | 0.12390 |
| `efficientnet_b0_7f71c8c81236` | 100%/17 | gray/224 | A:0.36/0.4 | False/0.8/False | none | 3e-05/0.0003 | 0.0001/0.2/16 | all/False/128 | 9/16 | 95.90% | 96.17% | 0.14872 |
| `efficientnet_b0_0c8d66cfab74` | 100%/42 | gray/224 | A:0.36/0.4 | False/0.8/False | none | 3e-05/0.001 | 0.0001/0.4/32 | last2/False/0 | 10/12 | 95.90% | 96.17% | 0.15285 |

#### ResNet18: all trials

30 records: 25 screening and 5 full-data runs.


| Trial ID | Train%/Seed | Input | View | Photo | Aug | LR backbone/head | Reg | Train | Epoch | Val Acc | Val F1 | Val BCE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `resnet18_070af9f53922` | 35%/42 | gray/224 | A:0.36/0.4 | False/1.0/True | basic | 0.0001/0.001 | 0.0001/0.4/32 | last/False/0 | 4/4 | 94.36% | 94.74% | 0.18126 |
| `resnet18_af690a384738` | 35%/42 | gray/224 | A:0.36/0.4 | False/0.8/False | basic | 0.0001/0.001 | 0.0001/0.4/32 | last/False/0 | 4/4 | 93.85% | 94.29% | 0.18186 |
| `resnet18_803f336e6a3e` | 35%/42 | gray/224 | A:0.36/0.4 | False/1.0/True | basic | 0.0001/0.0003 | 0.001/0.2/16 | last2/True/128 | 3/4 | 93.59% | 94.17% | 0.18871 |
| `resnet18_be94bc324e60` | 35%/42 | gray/224 | A:0.36/0.4 | False/1.0/False | basic | 0.0001/0.001 | 0.0001/0.4/32 | last/False/0 | 4/4 | 93.33% | 93.72% | 0.18176 |
| `resnet18_92cf32810174` | 35%/42 | gray/224 | A:0.36/0.4 | False/1.2/False | basic | 0.0001/0.001 | 0.0001/0.4/32 | last/False/0 | 4/4 | 92.82% | 93.40% | 0.18283 |
| `resnet18_5cc8a516c804` | 35%/42 | gray/224 | A:0.36/0.4 | False/1.0/True | basic | 3e-05/0.0003 | 0.0001/0.2/16 | all/False/128 | 4/4 | 92.82% | 92.93% | 0.20036 |
| `resnet18_6e4cf236147c` | 35%/42 | gray/224 | A:0.36/0.4 | False/1.0/True | basic | 3e-05/0.001 | 0.0001/0.4/32 | last2/False/0 | 4/4 | 92.56% | 93.18% | 0.18979 |
| `resnet18_869e00632544` | 35%/42 | gray/224 | A:0.4/0.36 | False/1.0/False | basic | 0.0001/0.001 | 0.0001/0.4/32 | last/False/0 | 4/4 | 92.31% | 93.09% | 0.17593 |
| `resnet18_d2d4a2e1b5d3` | 35%/42 | gray/224 | A:0.36/0.4 | False/1.0/True | strong | 0.0001/0.001 | 0.0001/0.4/32 | last/False/0 | 4/4 | 92.31% | 92.68% | 0.20021 |
| `resnet18_8df2fb61ed10` | 35%/42 | gray/224 | A:0.36/0.36 | False/1.0/False | basic | 0.0001/0.001 | 0.0001/0.4/32 | last/False/0 | 4/4 | 91.54% | 92.41% | 0.19384 |
| `resnet18_448a90dbd2cc` | 35%/42 | gray/160 | A:0.36/0.36 | False/1.0/False | basic | 0.0001/0.001 | 0.0001/0.4/32 | last/False/0 | 4/4 | 91.03% | 91.73% | 0.23342 |
| `resnet18_97bd632aa561` | 35%/42 | gray/224 | A:0.36/0.4 | True/1.0/False | basic | 0.0001/0.001 | 0.0001/0.4/32 | last/False/0 | 4/4 | 90.26% | 91.16% | 0.21073 |
| `resnet18_613f07e9b4bc` | 35%/42 | rgb/160 | A:0.36/0.36 | False/1.0/False | basic | 0.0001/0.001 | 0.0001/0.4/32 | last/False/0 | 4/4 | 90.26% | 90.87% | 0.24399 |
| `resnet18_94a7bef14754` | 35%/42 | rgb/224 | A:0.36/0.36 | False/1.0/False | basic | 0.0001/0.001 | 0.0001/0.4/32 | last/False/0 | 4/4 | 90.00% | 91.28% | 0.23583 |
| `resnet18_dc06b1f5f83e` | 35%/42 | gray/224 | C:0.06 | False/1.0/False | basic | 0.0001/0.001 | 0.0001/0.4/32 | last/False/0 | 4/4 | 90.00% | 91.24% | 0.23755 |
| `resnet18_a502599e45f6` | 35%/42 | gray/224 | A:0.36/0.32 | False/1.0/False | basic | 0.0001/0.001 | 0.0001/0.4/32 | last/False/0 | 4/4 | 89.49% | 90.79% | 0.21749 |
| `resnet18_9c8cdd392b15` | 35%/42 | gray/224 | A:0.36/0.4 | False/1.0/True | basic | 1e-05/0.001 | 0.001/0.4/32 | all/False/128 | 3/4 | 88.97% | 89.64% | 0.28798 |
| `resnet18_a0a13fe5c678` | 35%/42 | gray/224 | A:0.36/0.4 | False/1.0/True | none | 0.0001/0.001 | 0.0001/0.4/32 | last/False/0 | 4/4 | 88.72% | 88.48% | 0.30042 |
| `resnet18_9fdfc3c9068a` | 35%/42 | gray/224 | A:0.3/0.36 | False/1.0/False | basic | 0.0001/0.001 | 0.0001/0.4/32 | last/False/0 | 4/4 | 87.69% | 89.33% | 0.26663 |
| `resnet18_32ca26ecb247` | 35%/42 | gray/96 | A:0.36/0.36 | False/1.0/False | basic | 0.0001/0.001 | 0.0001/0.4/32 | last/False/0 | 4/4 | 87.44% | 88.14% | 0.31461 |
| `resnet18_72c55f954a9f` | 35%/42 | gray/224 | C:0.12 | False/1.0/False | basic | 0.0001/0.001 | 0.0001/0.4/32 | last/False/0 | 4/4 | 86.41% | 88.55% | 0.30388 |
| `resnet18_addc07b5ee7b` | 35%/42 | rgb/96 | A:0.36/0.36 | False/1.0/False | basic | 0.0001/0.001 | 0.0001/0.4/32 | last/False/0 | 3/4 | 81.54% | 81.63% | 0.43766 |
| `resnet18_8e01ac69345d` | 35%/42 | gray/224 | C:0.2 | False/1.0/False | basic | 0.0001/0.001 | 0.0001/0.4/32 | last/False/0 | 4/4 | 81.03% | 84.71% | 0.42024 |
| `resnet18_a31e1e3399e7` | 35%/42 | gray/224 | A:0.36/0.4 | False/1.0/True | basic | 0.0/0.0001 | 1e-05/0.5/16 | head/False/128 | 3/4 | 79.23% | 82.04% | 0.56138 |
| `resnet18_129ae47bdd20` | 35%/42 | gray/224 | A:0.36/0.4 | False/1.0/True | basic | 1e-05/0.0001 | 1e-05/0.5/32 | all/True/0 | 4/4 | 75.90% | 78.14% | 0.55238 |
| `resnet18_c6ea0a2cc80e` | 100%/73 | gray/224 | A:0.36/0.4 | False/1.0/True | basic | 0.0001/0.0003 | 0.001/0.2/16 | last2/True/128 | 16/23 | 96.67% | 96.91% | 0.18776 |
| `resnet18_31ccab35b043` | 100%/42 | gray/224 | A:0.36/0.4 | False/1.0/True | basic | 0.0001/0.0003 | 0.001/0.2/16 | last2/True/128 | 13/20 | 96.67% | 96.91% | 0.21713 |
| `resnet18_49074a23f071` | 100%/17 | gray/224 | A:0.36/0.4 | False/1.0/True | basic | 0.0001/0.0003 | 0.001/0.2/16 | last2/True/128 | 22/29 | 96.41% | 96.68% | 0.21340 |
| `resnet18_bf5f7753f95a` | 100%/42 | gray/224 | A:0.36/0.4 | False/1.0/True | basic | 0.0001/0.001 | 0.0001/0.4/32 | last/False/0 | 5/12 | 95.13% | 95.47% | 0.15323 |
| `resnet18_458b653eae88` | 100%/42 | gray/224 | A:0.36/0.4 | False/0.8/False | basic | 0.0001/0.001 | 0.0001/0.4/32 | last/False/0 | 5/12 | 94.87% | 95.28% | 0.15545 |

### Interpretation and limitations

- The audit corrected detected cross-partition duplicate exposure in the original
  image-level split. SFace grouping is heuristic; without ground-truth identity
  labels, complete subject disjointness cannot be certified.
- This finite search may discard configurations that improve with a longer
  screening budget. Repeated validation selection can produce optimistic
  validation scores; sealed test results are reported separately.
- Alignment was retained in all four winning configurations. RGB was selected
  for MobileNet and grayscale for the others; these are configuration-dependent
  observations, not universal preprocessing recommendations.
- CLAHE, gamma, smoothing and augmentation had no common winning setting across
  architectures. The selected EfficientNet configuration uses no augmentation.
- Joint hyperparameter changes do not isolate the effect of freezing depth or
  any other individual factor.
- Classification accuracy on detected faces differs from success over all input
  images; detection coverage and correct/all-original-test counts are separate.
- The training pipeline is project code built with PyTorch. Pretrained classifiers
  use official ImageNet weights, and face utilities are credited above. No
  GENKI-4K-pretrained checkpoint initialized the final study.
