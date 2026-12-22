# Natural Scene Classification

[Open the executed notebook](Natural_Scene_Classification.ipynb) · [Download the notebook](https://raw.githubusercontent.com/gogarazvanw7c/MAL/main/Natural_Scene_Classification.ipynb) · [Intel Image Classification dataset](https://www.kaggle.com/datasets/puneet6060/intel-image-classification)

How much does ImageNet pretraining help when classifying outdoor photographs? This project compares a CNN trained from scratch, a frozen ResNet-18 with a learned classification head and a small Vision Transformer (ViT) trained from scratch. Each model uses the same photographs at 96 × 96 pixels and predicts one of six labels — **buildings, forest, glacier, mountain, sea or street**.

**ResNet-18 classified 33 more photographs correctly than the CNN** in the Windows CPU run. The notebook includes a summary of predictions, confusion matrices, examples of errors and a t-SNE comparison. Open section 18 to inspect the saved outputs without training.

## Results on the official Intel test set

| Model at 96 × 96 px | Correct out of 3,000 | Accuracy | Macro-F1 |
| --- | ---: | ---: | ---: |
| Frozen ResNet-18 with ImageNet weights | 2,679 | **89.30%** | **89.54%** |
| Five-block CNN trained from scratch | 2,646 | 88.20% | 88.31% |
| Tiny ViT trained from scratch | 2,154 | 71.80% | 71.64% |
| Frozen ResNet-18 with random weights | 1,928 | 64.27% | 64.06% |
| 4 × 4 RGB grid | 1,638 | 54.60% | 53.24% |

The last two rows are controls. The random ResNet tests how much the architecture contributes without pretraining. The RGB grid uses only coarse colour information.

The audit compared decoded pixels and removed 28 training records, including three copies of test images. A stratified split with seed 36 left **11,204 training images** and **2,802 validation images**. All 3,000 official test images stayed in the evaluation. The 7,301 unlabelled images were excluded.

Both networks trained from scratch ran for 12 epochs. Validation macro-F1 determined the checkpoint or classifier setting for each model. ResNet-18 led the CNN by 1.23 macro-F1 percentage points. The paired 95% interval was 0.06 to 2.42 points over 2,000 within-class bootstrap samples. This interval measures test sampling uncertainty for the fitted models. Results can vary with the training seed, hardware and software.

### What the feature maps show

The three t-SNE plots use the same 1,200 validation photographs, 200 per class. The CNN produces 128 features per image, the ViT 64 and ResNet-18 512. Each plot has its own axes. Compare which classes mix within each plot. A cluster's position in one panel has no direct counterpart in another. The classifiers use the original features.

### Separate 224 px experiment

The extended study adds a frozen ResNet-18, a partially fine-tuned ResNet-18, a frozen DINOv2 ViT-S/14 and a weighted blend. In the earlier Kaggle T4 run, validation macro-F1 selected DINOv2. It classified 2,855 of 3,000 test photographs correctly (95.17% accuracy, 95.27% macro-F1). The notebook reports these runs separately from the Windows results above.

## Run the revised notebook

**Start with the notebook in a new folder.** Its `%%writefile` cells create the matching Python modules, including `study.py`, `app.py` and `predict.py`. The standalone scripts in the repository are from the earlier experiment. Running the notebook replaces files with matching names. Keep any existing results in a separate folder.

GitHub displays saved outputs. A local Streamlit session also needs the trained files in `results/`. A fresh run creates them, or you can copy the complete folder from a matching run.

### Option 1 — Kaggle

1. Import [Natural_Scene_Classification.ipynb](Natural_Scene_Classification.ipynb) into a new Kaggle notebook. Attach `puneet6060/intel-image-classification`.
2. Enable Internet for pretrained weights and select a GPU if available. A fresh Kaggle session defaults to `full`. For the five-model study, replace the `MODE = ...` line in the environment cell with `MODE = "base"`.
3. Run all cells in order. Check the run log in section 17 and the tables and figures in section 18.
4. To run the app locally, transfer the generated Python files, both requirements files and the complete `results/` directory from `/kaggle/working/` into one folder. Follow the local installation steps, then skip to the Streamlit section.

### Option 2 — Local JupyterLab

Place the notebook, [requirements.txt](requirements.txt) and [app-requirements.txt](app-requirements.txt) in a new folder. Open a terminal there. Use 64-bit Python 3.12 and create a virtual environment.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

**Both platforms** — install the CPU packages in the active environment.

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt -r app-requirements.txt jupyterlab
```

1. Allow the notebook to download the dataset, or extract the Intel archive and set `SCENE_DATA` to the parent of `seg_train`, `seg_test` and `seg_pred`. For example, in PowerShell use `$env:SCENE_DATA = "D:\Intel"` before launching JupyterLab. The first run needs Internet for uncached weights.
2. Run `python -m jupyter lab`, open the notebook and select the kernel from this environment.
3. Choose a mode in the environment cell and select **Run All**. A fresh local folder defaults to `base`. If `results/summary.csv` exists, the default is `verify-base`.

| Mode | Purpose |
| --- | --- |
| `base` | Train and evaluate the five 96 px systems and produce the plots. |
| `verify-base` | Check saved results offline and reconstruct all 18,000 ResNet-18 class scores from saved features. |
| `full` | Run all nine systems from the original photographs. |
| `extend` | Add the four 224 px systems to a completed base run using the original images. |
| `verify` | Check an existing nine-system run and rebuild the comparison tables. |

Once the notebook has written the modules, you can rerun a mode from the same directory. For example, `python study.py --mode verify-base` checks the saved five-model results.

## Try your own photograph in Streamlit

In the active environment, from the folder containing the generated `app.py` and `results/`, run the tests and start the local server.

```bash
python -m unittest -v test_app.py
python -m streamlit run app.py --server.address=127.0.0.1 --browser.gatherUsageStats=false
```

1. Open [127.0.0.1:8501](http://127.0.0.1:8501) or the local address printed in the terminal. Keep the terminal open.
2. Choose a classifier and upload one JPEG or PNG photograph up to 8 MiB, 16 megapixels and 8,192 pixels per side. The app processes the photograph locally in memory.
3. Select **Compare 96 px classifiers on this photo** to see how the CNN, ViT and ResNet-18 rank the same scene. Open **Compare feature maps from all three models** to inspect the fixed validation sample.
4. Press **Ctrl+C** in the server terminal to stop the app.

The app always picks one of the six labels, even for an unrelated image. A low top score prompts a review using a cutoff set on validation data. The review flag leaves the test denominator unchanged.

If a model is missing, check that `results/` contains `cnn.pt`, `vit.pt` and `transfer.npz` for the three main classifiers. Keep the validation files and `figures/tsne_comparison.png` with them. Pretrained backbones also need their weights locally or Internet access on first use. Tests that require unavailable photographs or additional models may be skipped.

## Sources

The starting point was [Shanmuka Sadhu's Intel CNN tutorial](https://medium.com/@shanmuka.sadhu/intel-image-classification-using-cnns-and-different-optimizers-8ba8b1ca514e). The notebook describes the changes to the architecture, split and evaluation protocol. It includes references for [ResNet](https://arxiv.org/abs/1512.03385), [Vision Transformer](https://arxiv.org/abs/2010.11929), [t-SNE](https://www.jmlr.org/papers/v9/vandermaaten08a.html) and [DINOv2](https://arxiv.org/abs/2304.07193).
