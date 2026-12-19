# Natural Scene Classification

The experiment asks whether scene classification can exceed 94% on **all 3,000** official Intel test photographs. The target requires at least 2,821 correct predictions. Each model sees the same class labels and file order. Hyperparameters, the choice of challenger and the confidence cutoff are chosen on validation data. No test cases are rejected for the target calculation.

[Open the full notebook](Natural_Scene_Classification.ipynb) · [Intel photographs](https://www.kaggle.com/datasets/puneet6060/intel-image-classification) · [Local upload demo](APP.md)

## Run in Kaggle

1. Download the notebook file via the raw download button. Create a new personal Kaggle notebook. Import the file and use an empty working directory. Keep the notebook private if retaining figures from the dataset.
2. Add the **Intel Image Classification** dataset by Puneet Bansal, identifier `puneet6060/intel-image-classification`. Select a GPU if available and enable Internet for the official weights. A CPU run takes substantially longer.
3. Run all cells in order. The setup cell keeps Kaggle's PyTorch and CUDA installation, checks timm and records library versions. The notebook writes the Python modules into the current directory and can replace files with the same names. Do not mix two runs in a folder.
4. Save the finished version and check the final verification output. Export `results/`, including `runtime.json`, `extension_summary.csv` and the individual predictions. Compare runs using split membership and metrics. Different hardware, numerical precision and software can change some predictions. Keep the CPU and GPU records separate.

A mounted dataset is preferred. The program can also resolve it through kagglehub or download and verify the archive. No access key belongs in the notebook or a public repository.

## Run locally

Use 64-bit CPython 3.12. The reference CPU environment is Linux x86-64. Allow several GB of RAM and at least 5 GB of free storage besides installed dependencies. The initial download is approximately 500 MB for the archive and both weight files. The 224 px residual run uses a temporary 1.4 GB feature cache.

Use the supplied Python modules or download the notebook and requirements file into an empty working directory. On Windows PowerShell, create and activate a virtual environment.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

On Linux use the following commands.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

Install the reference CPU editions before the remaining dependencies.

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip install jupyterlab
python -m jupyter lab
```

Select the environment's kernel and use **Run All**. Alternatively use the command line in the directory containing all modules.

| Command | Inputs and outcome |
| --- | --- |
| `python study.py` | Full study from source images to nine rows of results. |
| `python study.py --mode base` | Five original models at 96 px. |
| `python study.py --mode extend` | Existing base results and original photographs. Train the 224 px challengers and compute all comparisons. |
| `python study.py --mode verify` | Check an existing full results directory offline and regenerate the comparison tables and plot. |
| `python check_head.py` | Reconstruct 36,000 class scores from the stored test features of the two frozen classifiers. |

The notebook supports full, extend and verify through MODE. Keep the defaults for an independent reproduction. Leave SCENE_BASE_GPU unset to retain CPU inference for the five initial systems. For an all-CPU run on a GPU host, hide the GPU by setting CUDA_VISIBLE_DEVICES to an empty string before launching Python. The notebook enables the CUDA path for all supported networks on Kaggle. scikit-learn computations use the CPU.

## Data and models

If automatic data retrieval is unavailable, download the original [Kaggle archive](https://www.kaggle.com/datasets/puneet6060/intel-image-classification) and extract it under data. Alternatively set SCENE_DATA to the parent of seg_train, seg_test and seg_pred. The archive contains nested folders with those names. Images remain with their original authors. This public repository contains only source files and instructions.

| Resource | SHA-256 for the reference file |
| --- | --- |
| Intel archive | `3921405607c3e9d67a3459b6c629894c3a723aa1647f9310b6793da306e89337` |
| [ResNet-18 ImageNet V1](https://download.pytorch.org/models/resnet18-f37072fd.pth) | `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec` |
| [DINOv2 ViT-S/14](https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth) | `b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9` |

Both neural checkpoints are cached in the torch hub checkpoints directory. The fitted heads, predictions and test features are generated in results. For an offline workshop, cache the official weights in advance. Use only trusted weights.

## Reading the results

- The split audit removes three training copies of test photographs, twenty records with contradictory training labels and five redundant rows. This leaves 11,204 training images, 2,802 validation images and the official 3,000 test images. The 7,301 unlabelled photographs have no role in the scores.
- The initial study compares RGB, a random frozen ResNet-18, a small ViT, a compact CNN and a frozen ImageNet ResNet-18. The exploratory extension reuses that benchmark after the original results were known. It tests a frozen ResNet-18 at 224 px, its fine-tuned counterpart, a frozen DINOv2 transformer and a probability average of the two latter systems.
- In the blend, the DINOv2 weight ranges from 0.1 to 0.9 in steps of 0.1. The lowest tied weight wins. Decisions use the largest combined class score. No test label determines this choice.
- Inspect `extension_summary.csv` for the validation selection and the strict test target. Read `extension_paired.csv` for differences in accuracy and macro-F1 with stratified paired bootstrap intervals. The Wilson intervals describe one accuracy at a time. None of these intervals measures seed variability or performance on another collection.
- Inspect `extension_confusion.csv`, `extension_class_metrics.csv` and `extension_review.csv`. The latter reports accuracy among retained cases separately from accuracy on the full benchmark. The t-SNE plot uses only validation features from the original frozen model.
- The [Lab 4 example](https://www.kaggle.com/code/viorelsorinilie/image-classification-using-cnn-94-accuracy) reports accuracy on its own 2,806 validation images. Its demonstration uses glacier/21982.jpg. Compare protocols before comparing percentages.

## Local application

After a full run, follow [APP.md](APP.md) or use the commands below. The optional app does not need to be running while the experiment trains.

```bash
python -m pip install -r app-requirements.txt
python -m unittest -v test_app.py
python -m streamlit run app.py --server.address=127.0.0.1 --browser.gatherUsageStats=false
```

The notebook includes paper and software references and a statement describing AI assistance.
