"""Inference for the frozen ResNet-18 with the fitted six-class head."""
from io import BytesIO
import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from PIL import Image
import torch
from torchvision.models import ResNet18_Weights, resnet18

HEAD = Path(__file__).resolve().parent / "results" / "transfer.npz"
LABELS = {"buildings", "forest", "glacier", "mountain", "sea", "street"}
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
