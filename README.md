# Natural Scene Classification

This project compares a compact CNN trained from scratch with a frozen ImageNet ResNet-18. Controls include a coarse colour representation, the same residual network frozen at random initialization and a small Vision Transformer. A validation-only t-SNE map and a manual-review rule help interpret the predictions.

## Reproduce the experiment

1. Download [Natural_Scene_Classification.ipynb](Natural_Scene_Classification.ipynb) and [requirements.txt](requirements.txt) into an empty working directory. The notebook contains **all experimental source code**, including the app and its tests. The source cells write named files into the current directory and can replace files with the same names. Keep any earlier run elsewhere.
2. Use 64-bit CPython 3.12. The reference run used Linux x86-64, Python 3.12.16 and CPU wheels. Set aside several GB of free storage. The first run downloads about 410 MB for the data and weights, in addition to Python packages.
3. Create and activate an isolated environment. In Windows PowerShell use the following commands.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

On Linux use the following commands.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

4. Install the CPU builds first, then the pinned dependencies and JupyterLab.

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip install jupyterlab
python -m jupyter lab
```

5. Open the notebook, select the environment's Python kernel, leave MODE set to full and use Run All. Source cells write the Python modules. The execution cell launches the full experiment, prints progress, saves results and checks all 3,000 test photographs. The final cells display tables, figures and the review workload. For the optional app, follow the last notebook section.
6. If the Python modules have already been written, the following commands provide the equivalent terminal workflow. Choose one execution method per run. Do not run training in two processes in the same folder.

```bash
python run.py
python verify.py
```

## Input data and models

The original source is [Puneet Bansal, Intel Image Classification](https://www.kaggle.com/datasets/puneet6060/intel-image-classification). Images remain with their original authors. The public source contains no photographs. The downloader checks the following archive SHA-256 before extraction.

```text
3921405607c3e9d67a3459b6c629894c3a723aa1647f9310b6793da306e89337
```

If the download fails, remove any incomplete download in a new working copy. Download the original archive from Kaggle and extract it under data. Alternatively set SCENE_DATA to the directory that directly contains seg_train, seg_test and seg_pred. Nested folders with the same name are supported. The reference layout contains seg_train/seg_train/forest, seg_test/seg_test/forest and the other five category folders. Use the same version for a strict reproduction. Do not paste credentials in the notebook.

Torchvision fetches [ResNet18_Weights.IMAGENET1K_V1](https://docs.pytorch.org/vision/0.23/models/generated/torchvision.models.resnet18.html) into its model cache. The official weight file resnet18-f37072fd.pth has SHA-256 f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec. To prepare an offline demonstration, cache it once ahead of time.

## What to check

- The source contains 14,034 training and 3,000 test photographs. Filtering the training source removes three copies of test images, twenty conflicting rows and five redundant copies. Training, validation and testing retain 11,204, 2,802 and 3,000 images. Unlabelled prediction files are excluded.
- Inspect results/audit.csv, the five history files and results/summary.csv. The primary metric is macro-F1. Compare exact held-out rows in the five predictions files, class_metrics.csv, paired.csv and the confusion matrices. The verifier checks the recorded values independently.
- Inspect threshold.json, review.csv and the learned-feature map. The rejection policy is fitted to the validation score distribution. Accepted-case accuracy does not measure unconditional accuracy.
- The reference settings use seed 36, CPU execution, deterministic PyTorch algorithms and pinned library versions. Expect timing differences. Floating-point kernels, JPEG decoders and library builds can affect reproduction across machines. The bootstrap estimates test sampling uncertainty conditional on the fitted models and class counts.
- With a full existing output folder, python run.py --resume re-evaluates fitted models. Use python run.py --figures-only to reconstruct the figures and verify test hashes. Both modes require the source dataset. python verify.py checks existing result tables without downloading photographs.

## Optional local application

After the experiment, run the following in the same directory. Visit the displayed loopback address, choose a JPEG or PNG and inspect the six scores. Press Ctrl+C to stop the server. No user photographs are retained by the application.

```bash
python -m pip install -r app-requirements.txt
python -m unittest -v test_app.py
python -m streamlit run app.py --server.address=127.0.0.1 --browser.gatherUsageStats=false
```

Use the test examples forest/20056.jpg and mountain/20058.jpg to contrast automatic acceptance and manual review. Even an unrelated input receives one of the six labels. The application is a teaching demonstration. Sources, technical credit and the AI assistance statement are in the notebook.
