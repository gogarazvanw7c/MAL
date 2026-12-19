"""Run locally with python -m streamlit run app.py --server.address=127.0.0.1"""
from pickle import UnpicklingError
from zipfile import BadZipFile

import streamlit as st
import torch

from predict import (MODELS, blend_weight, classify_with, decode, load_classifier,
                     needs_review, validation_threshold)

st.set_page_config(page_title="Natural Scene Classification", layout="centered")


@st.cache_resource(show_spinner="Loading the selected classifier…")
def get_model(name):
    torch.set_num_threads(min(2, torch.get_num_threads()))
    return load_classifier(name)


st.title("Natural Scene Classification")
st.write("Choose an outdoor photograph. Switch models to compare how they rank the same scene.")
selection = st.selectbox("Classifier", list(MODELS.values()))
name = next(key for key, label in MODELS.items() if label == selection)
size = 96 if name == "transfer" else 224
upload = st.file_uploader(
    "Photograph", type=["jpg", "jpeg", "png"], max_upload_size=8,
    help="One still image, up to 16 megapixels and 8192 pixels on each side."
)
if upload is None:
    st.caption("Available labels include buildings, forest, glacier, mountain, sea and street.")
    st.stop()

try:
    image = decode(upload.getvalue())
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
             "its files in results/ as listed in APP.md.")
    st.stop()
except (RuntimeError, ValueError, OSError, ImportError, KeyError, AssertionError, EOFError,
        UnpicklingError, BadZipFile, TypeError):
    st.error(f"Could not run {selection}. Check the saved weights and dependencies in APP.md.")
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

st.divider()
st.write("These scores compare six labels. The model always picks one, even for an unrelated image. "
         "A high score does not guarantee a correct prediction.")
st.caption("The app processes the photograph locally and does not save it.")
