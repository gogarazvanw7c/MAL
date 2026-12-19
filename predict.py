"""Single-image inference for the four pretrained scene classifiers and their two-model blend."""
from io import BytesIO
import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torchvision.models import ResNet18_Weights, resnet18

HEAD = Path(__file__).resolve().parent / "results" / "transfer.npz"
LABELS = {"buildings", "forest", "glacier", "mountain", "sea", "street"}
MODELS = {
    "transfer": "ResNet-18 · frozen · 96 px",
    "frozen224": "ResNet-18 · frozen · 224 px",
    "tuned224": "ResNet-18 · fine-tuned · 224 px",
    "dino": "DINOv2 ViT-S/14 · frozen · 224 px",
    "blend": "Tuned ResNet-18 + DINOv2 · 224 px",
}
MAX_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 16_000_000


def review_threshold(path: Path = HEAD.parent / "threshold.json") -> float | None:
    """A missing file means no review rule has been fitted."""
    if not path.is_file():
        return None
    try:
        threshold = json.loads(path.read_text(encoding="utf-8"))["threshold"]
        if type(threshold) not in (int, float) or not 0 <= threshold <= 1:
            raise ValueError("Invalid cutoff.")
        return float(threshold)
    except (OSError, KeyError, TypeError, ValueError) as err:
        raise ValueError("The review rule is unavailable. Check results/threshold.json.") from err


def needs_review(top_score: float, threshold: float | None) -> bool:
    return threshold is not None and top_score < threshold


def decode(raw: bytes) -> Image.Image:
    """Check the actual format and dimensions before decoding any pixels."""
    if not raw or len(raw) > MAX_BYTES:
        raise ValueError("Choose a non-empty image of at most 8 MiB.")
    try:
        with Image.open(BytesIO(raw), formats=["JPEG", "PNG"]) as source:
            if source.width * source.height > MAX_PIXELS or max(source.size) > 8192:
                raise ValueError("Select an image up to 16 megapixels and 8192 pixels per side.")
            if getattr(source, "is_animated", False):
                raise ValueError("Choose a single still image.")
            return source.convert("RGB")
    except (OSError, SyntaxError, Image.DecompressionBombError) as err:
        raise ValueError("Choose a readable JPEG or PNG photograph.") from err


def model_input(image: Image.Image) -> torch.Tensor:
    """Apply the exact input transformation used in the experiment."""
    rgb = image.convert("RGB").resize((96, 96), Image.Resampling.BILINEAR)
    x = torch.from_numpy(np.array(rgb)).float() / 255.0
    x = (x - torch.tensor([0.485, 0.456, 0.406])) / torch.tensor([0.229, 0.224, 0.225])
    return x.permute(2, 0, 1).unsqueeze(0)


def read_head(path: Path) -> dict:
    shapes = {"mean": (512,), "scale": (512,), "coef": (6, 512), "intercept": (6,)}
    try:
        with np.load(path, allow_pickle=False) as data:
            head = {name: data[name].astype(np.float64) for name in shapes}
            labels = data["classes"].astype(str)
        if labels.shape != (6,) or set(labels) != LABELS:
            raise ValueError("Unexpected classes.")
        for name, shape in shapes.items():
            if head[name].shape != shape or not np.isfinite(head[name]).all():
                raise ValueError("Invalid classifier parameters.")
        if np.any(head["scale"] <= 0):
            raise ValueError("Feature scales must be positive.")
    except (BadZipFile, KeyError, ValueError, OSError, TypeError, EOFError) as err:
        raise ValueError("Restore results/transfer.npz or rerun the transfer experiment.") from err
    return dict(head, classes=labels)


def load_model(path: Path = HEAD):
    """Reuse the locally cached ImageNet weights if available."""
    head = read_head(path)
    net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1, progress=False)
    net.fc = torch.nn.Identity()
    return net.requires_grad_(False).eval().to(memory_format=torch.channels_last), head


@torch.inference_mode()
def classify(image: Image.Image, model) -> dict[str, float]:
    """Return all class scores, sorted by descending softmax probability."""
    net, head = model
    features = net(model_input(image)).numpy()[0]
    z = (features - head["mean"]) / head["scale"]
    logits = head["coef"] @ z + head["intercept"]
    scores = np.exp(logits - logits.max())
    scores /= scores.sum()
    return {str(head["classes"][i]): float(scores[i]) for i in np.argsort(-scores, kind="stable")}


def validation_threshold(name: str, folder: Path = HEAD.parent) -> float | None:
    """Use only the selected model's own validation distribution."""
    if name not in MODELS:
        raise ValueError("Unknown classifier.")
    if name == "transfer":
        return review_threshold(folder / "threshold.json")
    path = folder / f"{name}_val.csv"
    if not path.is_file():
        return None
    try:
        table = pd.read_csv(path, usecols=sorted(LABELS), float_precision="round_trip").to_numpy(dtype=float)
        if (table.shape != (2802, 6) or not np.isfinite(table).all() or
                table.min() < 0 or table.max() > 1 or
                not np.allclose(table.sum(axis=1), 1, atol=1e-5, rtol=0)):
            raise ValueError("Unexpected validation scores.")
        return float(np.quantile(table.max(axis=1), .10, method="linear"))
    except (OSError, ValueError, TypeError) as err:
        raise ValueError(f"The review rule is unavailable. Check results/{path.name}.") from err


def blend_weight(path: Path = HEAD.parent / "blend_history.csv") -> float:
    """Resolve ties by the first maximum in the stored validation search."""
    rows = pd.read_csv(path, usecols=["dino_weight", "macro_f1"], float_precision="round_trip")
    if (rows.empty or not np.isfinite(rows.to_numpy(dtype=float)).all() or
            not rows.macro_f1.between(0, 1).all() or not rows.dino_weight.between(0, 1).all()):
        raise ValueError("Check results/blend_history.csv.")
    return float(rows.loc[rows.macro_f1.idxmax(), "dino_weight"])


def load_classifier(name: str):
    """Import the optional encoders only when a user selects them."""
    if name == "transfer":
        return load_model()
    if name == "blend":
        return blend_weight(), load_classifier("dino"), load_classifier("tuned224")
    if name in ("frozen224", "tuned224"):
        from resnet224 import load224
        return load224(name)
    if name == "dino":
        import dino
        with np.load(HEAD.parent / "dino.npz", allow_pickle=False) as archive:
            head = dict(archive)
        if (str(head["pool"]) not in ("cls", "mean", "both") or
                list(head["classes"]) != dino.NAMES or not (head["scale"] > 0).all()):
            raise ValueError("Restore results/dino.npz or rerun the DINOv2 experiment.")
        return dino.encoder(), head
    raise ValueError("Unknown classifier.")


@torch.inference_mode()
def classify_with(name: str, image: Image.Image, model) -> dict[str, float]:
    """Reuse the experiment's transformations and precision for one photograph."""
    if name == "transfer":
        scores = classify(image, model)
    elif name == "blend":
        weight, dino_model, tuned_model = model
        first = classify_with("dino", image, dino_model)
        second = classify_with("tuned224", image, tuned_model)
        pooled = {k: weight * first[k] + (1 - weight) * second[k] for k in sorted(LABELS)}
        scores = dict(sorted(pooled.items(), key=lambda pair: pair[1], reverse=True))
    elif name in ("frozen224", "tuned224"):
        from resnet224 import classify224
        scores = classify224(image, model)
    elif name == "dino":
        import dino
        encoder, head = model
        with torch.autocast(dino.DEVICE, dtype=dino.AMP):
            x = dino.features(encoder, [dino.transform(image)])
        p = dino.apply_head(x, head)[0]
        scores = {dino.NAMES[i]: float(p[i]) for i in np.argsort(-p, kind="stable")}
    else:
        raise ValueError("Unknown classifier.")
    values = np.array(list(scores.values()))
    if (set(scores) != LABELS or not np.isclose(values.sum(), 1) or
            not np.all((0 <= values) & (values <= 1))):
        raise ValueError("Invalid prediction. Check the selected model files.")
    return scores
