# ArSLVision: unified program (Part B) and web application (Part C)

Arabic Sign Language alphabet recognition (32 letters, ArSL21L dataset).
CPCS-432 Artificial Intelligence (II), final project, Option 2 (multi-model framework).
Group: Saudah Almhary (2206655), Nawal Alghamdi (2206918), Retal Alzahrani (2207281), Jana Alshehri (2205985).

> **Educational use only.** This is a course project, not a certified sign-language interpreter.

## Contents
```
ArSLVision_App/
├── config.yaml                 # all model paths and settings (one place to change)
├── requirements.txt
├── server.py                   # Part C backend: Flask REST API (/api/info, /api/analyze), models loaded once
├── static/                     # Part C frontend: index.html (app view), index_full.html, style.css, app.js, logo
├── examples/                   # test images (unseen signers) shown in the app
├── arslvision/                 # Part B: unified program, one module per task
│   ├── pipeline.py             #   ArSLVision class, single entry point analyze(image)
│   ├── classification_a1.py    #   Assignment 1: 6 classical pipelines + 2 CNNs per member (32 models)
│   ├── classification_a2.py    #   Assignment 2: transfer learning, fine-tuning, improved per member (12 models)
│   ├── detection.py            #   SSD300, Faster R-CNN, RetinaNet, YOLOv8n + Weighted Boxes Fusion
│   ├── segmentation.py         #   SegFormer-B0, U-Net, DeepLabV3+, FCN
│   ├── framework.py            #   main contribution: Stages 1-4 (+ Grad-CAM)
│   └── common.py               #   config, paths, input validation, timing
├── tools/self_test.py          # end-to-end check on test images
├── deploy/space_start.py       # start script of the Hugging Face Space (optional deployment)
├── Run_ArSLVision_App.ipynb    # one-click run in Google Colab
└── Deploy_to_HuggingFace.ipynb # optional: public deployment on Hugging Face Spaces
```
The trained weights (about 2.4 GB) are **not** inside this folder: they stay in the group's shared Google Drive folder
(`CPCS432_assignment1_assignment2`), and every path is listed in `config.yaml`.

**Weights (Google Drive, view access):** <https://drive.google.com/drive/folders/1pLPH4NG8191N414r2tRS6xvKFYYjLDBW?usp=drive_link>

## How to run (Google Colab)
1. Add the shared folder `CPCS432_assignment1_assignment2` to *My Drive* (Shared with me > Add shortcut).
2. Copy this folder to `CPCS432_assignment1_assignment2/Final_Project/ArSLVision_App`.
3. Open `Run_ArSLVision_App.ipynb` in Colab (GPU recommended, CPU works) and run all cells. It:
   * installs `ultralytics`, `segmentation-models-pytorch`, `flask`;
   * runs `tools/self_test.py` (accuracy on test images and agreement with the saved results);
   * starts the website and prints a public https link (Cloudflare quick tunnel) and a Colab link.

Locally (with the Drive folder synced): set `project_root` in `config.yaml`, then
```
pip install -r requirements.txt
python tools/self_test.py --data <folder that contains sign_data/images> --n 30
python server.py         # http://127.0.0.1:8000   (add --tunnel for a public link)
```

## Using the program
```python
from arslvision import ArSLVision
system = ArSLVision()                         # loads all 61 models once (about 2-4 minutes from Drive)
r = system.analyze("hand.jpg")                # or an RGB numpy array
r["framework"]["letter"], r["framework"]["confidence"]   # main contribution
r["classification"]      # every A1/A2 model: member, model, letter, confidence, probabilities, ms
r["detection"]           # every detector: boxes (pixels) with letter and confidence
r["segmentation"]        # every segmentation model: hand mask (H x W), hand ratio, ms
r["timing_ms"], r["total_ms"]
system.analyze(img, tasks=["framework"])                       # only the main contribution
system.analyze(img, tasks=["classification_a1"], members=["Nawal"])
```

## Preprocessing (same as training)
| Models | Input |
|---|---|
| A1 Saudah | 128 x 128 (INTER_AREA); LBP (8,1)+(16,2) 4x4 grid; ORB + BoVW K=200; CNN 128 x 128 RGB |
| A1 Nawal | 64 x 64 grey; HOG 12 orientations 16x16 cells; SIFT + BoVW K=64; CNN 64 x 64 grey |
| A1 Retal | 64 x 64; HOG 9 orientations 8x8 cells; dense RootSIFT + spatial BoVW 128 words; CNN 64 x 64 RGB |
| A1 Jana | 128 x 128 grey; LBP (8,1) 4x4 grid; Gabor 12 filters; CNN 64 x 64 RGB |
| A2 DenseNet121 | 224 (INTER_AREA); T2.1/T2.2 ImageNet normalisation outside, improved model inside |
| A2 MobileNetV2 | 224 (tf bilinear), `mobilenet_v2.preprocess_input` |
| A2 EfficientNetB0 | 224 (tf bilinear), 0-255 (preprocessing inside the model) |
| A2 ResNet50 | 224 (PIL bilinear), ImageNet normalisation |
| Detectors | full image (each model resizes internally); YOLOv8n imgsz 416 |
| Segmentation | SegFormer 256 [0,1]; U-Net 256, DeepLabV3+ 416, FCN 320 with ImageNet normalisation |
| Framework | WBF box -> square crop +25% -> 224 x 224; average mask; ImageNet normalisation |

## Results
See the **About** page of the application (read from the saved result files): the framework reaches
97.3% test accuracy (best single model: YOLOv8n 95.4%; McNemar p < 0.001).

## Web application (Part C)
* **Backend** (`server.py`, Flask): loads every model once at start-up; `POST /api/analyze` validates the upload
  (type, size up to 10 MB, readable image) and returns all results as JSON with clear error messages;
  `GET /api/info` returns the members, example images and the saved test results.
* **Frontend** (`static/`, HTML + CSS + JavaScript), two tabs:
  * **Analyze**: drag-and-drop upload or test images, task and member selection, Grad-CAM choice; the framework
    letter, confidence and top-5, then result tabs: *Framework* (the four stages and the 9 branches),
    *Members' models* (side by side), *Detection* (boxes), *Segmentation* (masks) and *Time* (every step).
  * **About**: dataset, project, the test results of every model (framework vs models, ablation, detection,
    segmentation, Assignment 1 baselines), the team and their models, and the educational-use notice.

