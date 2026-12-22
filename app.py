"""Run locally with python -m streamlit run app.py --server.address=127.0.0.1"""
from pathlib import Path
from pickle import UnpicklingError
from zipfile import BadZipFile

import streamlit as st
import torch

from predict import (CHECKPOINTS, HEAD, MODELS, available_models, blend_weight, classify_with, decode, load_classifier,
                     needs_review, validation_threshold)

st.set_page_config(page_title="Natural Scene Classification", layout="centered")


@st.cache_resource(show_spinner="Loading the selected classifier…")
def cached_model(name, revision):
    torch.set_num_threads(min(2, torch.get_num_threads()))
    return load_classifier(name)


def get_model(name):
    revision = tuple((HEAD.parent / filename).stat().st_mtime_ns for filename in CHECKPOINTS[name])
    return cached_model(name, revision)


st.title("Natural Scene Classification")
st.write("Choose an outdoor photograph. Switch models to compare how they rank the same scene.")
ready = available_models()
if not ready:
    st.info("No trained classifiers found. Run the notebook in base mode or use the command below.")
    st.code("python study.py --mode base", language="bash")
    st.stop()
selection = st.selectbox("Classifier", [MODELS[key] for key in ready])
name = next(key for key, label in MODELS.items() if label == selection)
size = 96 if name in ("transfer", "cnn", "vit") else 224
figure = Path(__file__).resolve().parent / "results" / "figures" / "tsne.png"
comparison = figure.with_name("tsne_comparison.png")
if comparison.is_file():
    with st.expander("Compare feature maps from all three models"):
        st.image(str(comparison), width="stretch")
        st.caption("Each t-SNE map uses the same 1,200 validation photos, 200 per class. "
                   "Look for nearby colours within each map. Positions cannot be compared "
                   "across maps. Your upload is not part of this sample.")
elif figure.is_file():
    with st.expander("Explore the ResNet-18 feature map"):
        st.image(str(figure), width="stretch")
        st.caption("t-SNE of 1,200 validation photographs, 200 per class. Nearby points "
                   "have similar frozen 96 px ResNet-18 features. The uploaded photo is "
                   "not part of this projection.")
upload = st.file_uploader(
    "Photograph", type=["jpg", "jpeg", "png"], max_upload_size=8,
    help="One still image, up to 16 megapixels and 8192 pixels on each side."
)
example = Path(__file__).resolve().parent / "examples" / "10024.jpg"
use_example = upload is None and example.is_file() and st.checkbox("Try the glacier validation photo from slide 15")
if upload is None and not use_example:
    st.caption("Available labels include buildings, forest, glacier, mountain, sea and street.")
    st.stop()

try:
    image = decode(example.read_bytes() if use_example else upload.getvalue())
except ValueError as err:
    st.error(str(err))
    st.stop()

try:
    if name == "blend":
        model = (blend_weight(), get_model("dino"), get_model("tuned224"))
        st.caption(f"Validation selected {model[0]:.0%} DINOv2 and {1 - model[0]:.0%} "
                   "fine-tuned ResNet-18 for the weighted average of class scores.")
    else:
        model = get_model(name)
    scores = classify_with(name, image, model)
except FileNotFoundError:
    st.error(f"Missing files for {selection}. Generate the model using the notebook or restore "
             "its files in results/ as listed in README.md.")
    st.stop()
except (RuntimeError, ValueError, OSError, ImportError, KeyError, AssertionError, EOFError,
        UnpicklingError, BadZipFile, TypeError):
    st.error(f"Could not run {selection}. Check the saved weights and dependencies in README.md.")
    st.stop()

photo, ranking = st.columns(2, gap="large")
best, second = list(scores)[:2]
with photo:
    st.subheader("Photograph")
    st.image(image, width="stretch")
    st.caption(f"Original size {image.width} × {image.height} px. Model input {size} × {size} px.")
with ranking:
    st.subheader(f"Predicted scene — {best}")
    for label, score in scores.items():
        st.progress(score, text=f"{label.capitalize()}  {score:.1%}")
    gap = 100 * (scores[best] - scores[second])
    st.caption(f"The leading score exceeds {second} by {gap:.1f} percentage points.")
try:
    threshold = validation_threshold(name)
except ValueError as err:
    st.warning(str(err))
    threshold = None

if threshold is not None:
    if needs_review(scores[best], threshold):
        st.warning(
            f"Review this photograph. The top score falls below the validation cutoff "
            f"of {threshold:.2%}. Compare {best} and {second}, or choose another label "
            "if neither describes the scene."
        )
    else:
        st.caption(f"The top score meets the validation cutoff of {threshold:.2%}.")
    st.caption("The cutoff retains about 90% of this model’s validation images. "
               "The fraction may differ for your own photographs.")
else:
    st.caption("Review suggestions are unavailable for this model.")

peers = [key for key in ("transfer", "cnn", "vit") if key in ready]
if len(peers) > 1 and st.checkbox("Compare 96 px classifiers on this photo"):
    rows = []
    for key in peers:
        try:
            values = scores if key == name else classify_with(key, image, get_model(key))
            top = next(iter(values))
            rows.append({"Model": MODELS[key], "Prediction": top, "Top score": f"{values[top]:.2%}"})
        except (RuntimeError, ValueError, OSError, ImportError, KeyError, UnpicklingError, EOFError):
            st.warning(f"Could not load {MODELS[key]}. Check its checkpoint and dependencies.")
    if rows:
        st.table(rows)
        st.caption("These are per-image scores. Use test accuracy and macro-F1 for model comparisons.")

st.divider()
st.write("These scores compare six labels. The model always picks one, even for an unrelated image. "
         "A high score does not guarantee a correct prediction.")
st.caption("The app processes the photograph locally and does not save it.")