# Natural Scene Classification demo

This optional local Streamlit app applies the frozen ResNet-18 and the fitted logistic classifier. It accepts a single JPEG or PNG and shows all six scores, the lead over the runner-up and a review message for a low top score.

## Start the app

1. Activate the Python 3.12 environment set up in the project README. Work in the directory containing `app.py`.
2. Keep the fitted head at `results/transfer.npz` and the optional validation cutoff at `results/threshold.json`. If you change either file, restart the app.
3. Install the extra dependency and start a local server.

```bash
python -m pip install -r app-requirements.txt
python -m streamlit run app.py --server.address=127.0.0.1 --server.headless=true --global.developmentMode=false --browser.gatherUsageStats=false
```

Open [the local app](http://127.0.0.1:8501) or follow the local URL printed by Streamlit. Stop with Ctrl+C. The app does not save uploaded photographs or send them to an external inference service. Use images you have permission to process.

For an offline workshop, run a test upload once while online. Torchvision obtains the official [ResNet-18 ImageNet-1K V1 weights](https://download.pytorch.org/models/resnet18-f37072fd.pth) if they are missing. Reuse that environment and cache. To find the offline checkpoint location, run the following command.

```bash
python -c "from pathlib import Path; import torch; print(Path(torch.hub.get_dir()) / 'checkpoints' / 'resnet18-f37072fd.pth')"
```

The weight file has SHA-256 `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`. Only use trusted weights.

## Demonstration in under one minute

The following two files are in the [Intel archive](https://www.kaggle.com/datasets/puneet6060/intel-image-classification). Scores below come from the supplied model.

1. Upload `seg_test/seg_test/forest/20056.jpg`. The top score is about 99.7% for forest.
2. Upload `seg_test/seg_test/mountain/20058.jpg`. The model assigns about 57.9% to mountain and 38.9% to sea. Explain why a reviewer might want to see the second choice.
3. Explain that the highest softmax score ranks the available labels. A photograph from another category will still receive one of them. A small gap can indicate competition between labels, but the review rule uses the top score alone.

The rule flags a case when its unrounded maximum score falls strictly below the threshold chosen on validation data. The threshold targets about 90% automatic coverage on that split. Future coverage and correctness can differ. Without the JSON file, the app still displays the ranking and omits the rule.

## Input and verification

The upload limit is 8 MiB, 16 megapixels and 8,192 pixels per side. Use a single still image. The app converts stored pixels to RGB and resizes the full frame to 96 × 96 with bilinear interpolation, just as in training. It ignores EXIF orientation, so save phone images upright first. No additional image is added to the training set.

```bash
python -m unittest -v test_app.py
```

Tests cover a valid PNG upload, invalid input, grayscale and alpha conversion, missing or broken model parameters and both sides of the review threshold. The integration test additionally requires the original `seg_test` directory under `data` or `SCENE_DATA` and the exported `results/transfer_predictions.csv`. It compares the first image in each class with the corresponding recorded label and six batch scores. Top predictions must agree and the maximum absolute difference across 36 scores must be below 0.0001. The test skips this comparison if the source images or CSV are unavailable.
