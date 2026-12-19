"""Run locally with python -m streamlit run app.py --server.address=127.0.0.1"""
import streamlit as st
import torch

from predict import classify, decode, load_model, needs_review, review_threshold

st.set_page_config(page_title="Natural Scene Classification", layout="centered")


@st.cache_resource(show_spinner="Loading the frozen ResNet-18 and six-class classifier…")
def get_model():
    torch.set_num_threads(min(2, torch.get_num_threads()))
    return load_model()


st.title("Natural Scene Classification")
st.write("Choose an outdoor photograph. The model ranks six possible scene labels.")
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
    scores = classify(image, get_model())
except ValueError as err:
    st.error(str(err))
    st.stop()
except (RuntimeError, OSError):
    st.error("Could not load or run ResNet-18. Check the local weights and installation in APP.md.")
    st.stop()

photo, ranking = st.columns(2, gap="large")
best, second = list(scores)[:2]
with photo:
    st.subheader("Photograph")
    st.image(image, width="stretch")
    st.caption(f"Original size {image.width} × {image.height} px. Model input 96 × 96 px.")
with ranking:
    st.subheader(f"Predicted scene — {best}")
    for label, score in scores.items():
        st.progress(score, text=f"{label.capitalize()}  {score:.1%}")
    gap = 100 * (scores[best] - scores[second])
    st.caption(f"The leading score exceeds {second} by {gap:.1f} percentage points.")
try:
    threshold = review_threshold()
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
    st.caption("The cutoff retains about 90% of validation images. "
               "The fraction may differ for your own photographs.")

st.divider()
st.write("These scores compare six labels. The model always picks one, even for an unrelated image. "
         "A high score does not guarantee a correct prediction.")
st.caption("Project 3.6 uses a frozen ImageNet ResNet-18 and logistic regression trained on Intel scenes.")
