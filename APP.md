# Natural Scene Classification demo

The local Streamlit app ranks six labels for one JPEG or PNG. Upload a photograph once and use the classifier menu to compare four pretrained models and a blend of two of them on the same scene. The default is the 96 px ResNet-18 used in the original experiment.

## Start the app

1. Activate the Python environment described in the README. Work in the directory containing `app.py`.
2. Run the notebook or use the supplied experimental results. Keep each fitted classifier and its own validation scores together in `results/`. Restart Streamlit if you replace a checkpoint.
3. Install the extra dependency and start the local server.

```bash
python -m pip install -r app-requirements.txt
python -m streamlit run app.py --server.address=127.0.0.1 --server.headless=true --global.developmentMode=false --browser.gatherUsageStats=false
```

Open [the local app](http://127.0.0.1:8501) or follow the local URL printed by Streamlit. Stop with Ctrl+C. The app does not save uploaded photographs or send them to an external inference service. Use images you have permission to process.

| Classifier | Required fitted files in results/ | Optional review data in results/ |
| --- | --- | --- |
| Frozen ResNet-18, 96 px | `transfer.npz` | `threshold.json` |
| Frozen ResNet-18, 224 px | `frozen224.npz` | `frozen224_val.csv` |
| Fine-tuned ResNet-18, 224 px | `frozen224.npz` and `tuned224.pt` | `tuned224_val.csv` |
| Frozen DINOv2 ViT-S/14, 224 px | `dino.npz` | `dino_val.csv` |

The fifth option averages scores from the fine-tuned ResNet-18 and DINOv2. It needs both sets of fitted files, `blend_history.csv` for the weight with the highest validation macro-F1 and optionally `blend_val.csv` for its review cutoff. The first maximum wins a tie.

For an offline workshop, try each model once while online. The first prediction may download the official [ResNet-18 ImageNet-1K V1 weights](https://download.pytorch.org/models/resnet18-f37072fd.pth) or [DINOv2 ViT-S/14 weights](https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth). Reuse the same environment and cache. To locate the cache, run the following command.

```bash
python -c "from pathlib import Path; import torch; print(Path(torch.hub.get_dir()) / 'checkpoints')"
```

Only use trusted weights. The reference SHA-256 digests are shown below.

```text
resnet18-f37072fd.pth        f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec
dinov2_vits14_pretrain.pth   b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9
```

## Demonstration in under one minute

The following files are in the [Intel archive](https://www.kaggle.com/datasets/puneet6060/intel-image-classification). The example scores come from the 96 px reference run.

1. Upload `seg_test/seg_test/forest/20056.jpg`. The top score is about 99.7% for forest.
2. Upload `seg_test/seg_test/mountain/20058.jpg`. The baseline assigns about 57.9% to mountain and 38.9% to sea. Explain why a reviewer might want to see the second choice.
3. Switch to a 224 px model and describe whether the ranking and review recommendation change. For the image used in Lab 4, try `seg_test/seg_test/glacier/21982.jpg` instead.

The review rule flags a case when its unrounded maximum score falls strictly below the tenth percentile of the selected model’s validation maxima. This targets about 90% automatic coverage on validation data. Future coverage and correctness can differ. The app still displays the ranking if review data are missing. A large score gap alone does not establish that the label is correct. The six scores are uncalibrated, and a photograph outside these six categories still receives a label.

## Input and verification

The upload limit is 8 MiB, 16 megapixels and 8,192 pixels per side. Use a single still image. The app converts stored pixels to RGB and resizes the full frame using the training pipeline for the selected model. Both ResNet resolutions use bilinear interpolation. DINOv2 uses bicubic interpolation. The app ignores EXIF orientation, so save phone images upright first. No upload is added to the training set.

```bash
python -m unittest -v test_app.py
```

Tests cover the classifier menu, valid and malformed uploads, grayscale and alpha conversion, missing or broken baseline parameters, validation scores and both sides of the review threshold. The five integration checks require the original `seg_test` directory under `data` or `SCENE_DATA` and the corresponding exported prediction files. They use the first test image of each class and compare six recorded scores per image. All top labels must agree. Each absolute score difference must be below 0.0001 for ResNet or 0.02 for DINOv2 and the blend. DINOv2’s reduced-precision attention can round differently across batch sizes. An integration check is skipped when its source images or prediction file are missing. Compare predictions from the same software and hardware environment when verifying numerical agreement.
