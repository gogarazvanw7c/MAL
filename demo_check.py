"""Reproduce the scores shown for the example in the local Streamlit app."""
import json
from pathlib import Path

import torch

from predict import HEAD, classify_with, decode, load_classifier, validation_threshold


def demo():
    torch.set_num_threads(2)
    raw = (Path(__file__).parent / "examples" / "10024.jpg").read_bytes()
    image = decode(raw)
    results = {}
    for key in ("cnn", "vit", "transfer"):
        scores = classify_with(key, image, load_classifier(key))
        results[key] = {"scores": scores, "cutoff": validation_threshold(key)}
        print(key, results[key])
    (HEAD.parent / "example_scores.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    demo()

