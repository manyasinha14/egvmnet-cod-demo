"""EG-VMNet camouflaged object detection demo (Streamlit).

Run locally:   streamlit run app.py
"""
import io
import os
import time
import urllib.request

import numpy as np
import streamlit as st
import torch
from PIL import Image, ImageFilter, ImageOps

from egvmnet import IMG_SIZE, load_model, predict

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.environ.get("EGV_WEIGHTS", os.path.join(HERE, "weights", "egvmnet_fp16.pth"))
MAX_SIDE = 1600  # larger photos are downscaled first; the model itself works at 352x352

st.set_page_config(page_title="EG-VMNet | Camouflaged Object Detection", layout="wide")


def weights_url():
    try:
        return st.secrets.get("WEIGHTS_URL") or os.environ.get("WEIGHTS_URL")
    except Exception:
        return os.environ.get("WEIGHTS_URL")


def find_weights():
    """The weights file may sit in weights/, next to app.py, or anywhere else in the repository."""
    if os.path.exists(WEIGHTS):
        return WEIGHTS
    hits = []
    for root, dirs, files in os.walk(HERE):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        hits += [os.path.join(root, f) for f in files if f.lower().endswith((".pth", ".pt"))]
    hits.sort(key=lambda p: ("egvmnet" not in os.path.basename(p).lower(), -os.path.getsize(p)))
    return hits[0] if hits else None


@st.cache_resource(show_spinner="Loading EG-VMNet...")
def get_model():
    path = find_weights()
    if path is None and weights_url():
        os.makedirs(os.path.dirname(WEIGHTS), exist_ok=True)
        urllib.request.urlretrieve(weights_url(), WEIGHTS)
        path = WEIGHTS
    if path is None:
        return None
    if os.path.getsize(path) < 1_000_000:
        raise RuntimeError(f"{os.path.relpath(path, HERE)} is only {os.path.getsize(path)} bytes; "
                           "the upload was incomplete. Upload egvmnet_fp16.pth (about 23 MB) again.")
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))  # more threads is slower for this model
    return load_model(path)


def overlay(img, mask, color, alpha):
    """Tints the detected region and draws its outline."""
    base = np.asarray(img, dtype=np.float32)
    m = mask.astype(np.float32)[..., None]
    tint = base * (1 - alpha * m) + np.array(color, np.float32) * alpha * m
    mask_img = Image.fromarray((mask * 255).astype(np.uint8))
    k = max(3, (min(img.size) // 200) * 2 + 1)
    outline = np.asarray(mask_img.filter(ImageFilter.MaxFilter(k)), np.uint8) > 0
    outline &= ~mask.astype(bool)
    tint[outline] = color
    return Image.fromarray(np.clip(tint, 0, 255).astype(np.uint8))


def to_png(arr_or_img):
    im = arr_or_img if isinstance(arr_or_img, Image.Image) else Image.fromarray(arr_or_img)
    buf = io.BytesIO(); im.save(buf, format="PNG")
    return buf.getvalue()


def hex_to_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


# ---- sidebar ------------------------------------------------------------------------------------
with st.sidebar:
    st.header("Settings")
    thr = st.slider("Detection threshold", 0.05, 0.95, 0.5, 0.05,
                    help="Pixels whose probability is above this value count as the camouflaged object.")
    alpha = st.slider("Highlight opacity", 0.0, 1.0, 0.5, 0.05)
    color = hex_to_rgb(st.color_picker("Highlight colour", "#FF3B30"))
    show_edge = st.checkbox("Show predicted edge map", True)
    tta = st.checkbox("Flip averaging (slower, slightly smoother)", False)
    st.divider()
    st.markdown(
        "**EG-VMNet** combines a ConvNeXt + Vision Mamba encoder, Mamba context fusion decoder and an "
        "edge-guided refinement stage (12.2 M parameters).\n\n"
        "Test results ($S_\\alpha$): CAMO 0.756 · COD10K 0.795 · NC4K 0.822.")

# ---- main ---------------------------------------------------------------------------------------
st.title("EG-VMNet: Camouflaged Object Detection")
st.write("Upload a photo of an animal or object that blends into its background. "
         "The model highlights the hidden object and its boundary.")

model = get_model()
if model is None:
    found = sorted(f for f in os.listdir(HERE) if not f.startswith("."))
    st.error("Model weights not found. Upload `egvmnet_fp16.pth` (about 23 MB) to the GitHub repository "
             "(any folder), or set a `WEIGHTS_URL` secret.\n\nFiles the app can see: " + ", ".join(found))
    st.stop()

files = st.file_uploader("Images (JPG, PNG, WebP)", type=["jpg", "jpeg", "png", "webp", "bmp"],
                         accept_multiple_files=True)
shot = st.camera_input("Take a photo") if st.toggle("Use my camera instead") else None

inputs = [(f.name, f) for f in (files or [])]
if shot is not None:
    inputs.append(("camera.png", shot))
if not inputs:
    st.info("Add one or more images to start.")
    st.stop()

for name, f in inputs:
    try:
        img = ImageOps.exif_transpose(Image.open(f)).convert("RGB")
    except Exception as e:
        st.warning(f"Could not read {name}: {e}")
        continue
    if max(img.size) > MAX_SIDE:
        img.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)

    t0 = time.time()
    prob, edge = predict(model, img, IMG_SIZE, flip_tta=tta)
    dt = time.time() - t0
    mask = prob > thr
    area = 100 * mask.mean()

    st.subheader(name)
    m1, m2, m3 = st.columns(3)
    m1.metric("Object area (of image)", f"{area:.1f}%")
    m2.metric("Peak confidence", f"{prob.max():.2f}")
    m3.metric("Inference time", f"{dt:.1f} s")
    if not mask.any():
        st.info("No camouflaged object above the threshold. Try lowering the detection threshold.")

    over = overlay(img, mask, color, alpha)
    prob_u8 = (prob * 255).astype(np.uint8)
    panels = [("Input", img), ("Detection", over), ("Probability map", prob_u8)]
    if show_edge:
        panels.append(("Edge map", (edge * 255).astype(np.uint8)))
    for col, (cap, im) in zip(st.columns(len(panels)), panels):
        col.image(im, caption=cap, width="stretch")

    stem = os.path.splitext(name)[0]
    d1, d2, _ = st.columns([1, 1, 3])
    d1.download_button("Download mask", to_png((mask * 255).astype(np.uint8)), f"{stem}_mask.png",
                       "image/png", key=f"mask_{name}")
    d2.download_button("Download overlay", to_png(over), f"{stem}_overlay.png", "image/png", key=f"over_{name}")
    st.divider()
