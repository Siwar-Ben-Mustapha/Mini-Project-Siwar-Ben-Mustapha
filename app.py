"""Smart Bin app.    Run: streamlit run app.py"""
import hashlib
import hmac
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageOps

import api
from model import CLASSES, Ensemble, load_model, make_eval_transform, predict

MODEL_FILE = Path("model.pt")
TEST_FOLDER = Path("data/test")
TEST_CACHE = Path("test_probs.pt")          # test probabilities computed once offline by predict_test.py
RESULTS_FILE = Path("runs/results.jsonl")

st.set_page_config(page_title="Smart Bin", page_icon="♻️", layout="centered")

# Which bin, for each material (French household sorting rules).
BINS = {
    "cardboard": ("Paper & cardboard bin", "#1f77d0", "Flatten it first. It must be dry and clean."),
    "paper": ("Paper & cardboard bin", "#1f77d0", "Dry and clean paper only: greasy or dirty paper goes in the general waste."),
    "glass": ("Glass bin", "#2e9e5b", "Bottles and jars, without the lid. Never put broken window glass or crockery there."),
    "metal": ("Yellow recycling bin", "#e0a800", "Cans, tins, aerosols and metal lids. No need to wash them, just empty them."),
    "plastic": ("Yellow recycling bin", "#e0a800", "All plastic packaging goes here, including bottles, trays and films."),
}
EMOJI = {"cardboard": "📦", "paper": "📄", "glass": "🍾", "metal": "🥫", "plastic": "🧴"}
NOT_SURE = 0.50      # below this confidence we say "not sure" and show the two best guesses

st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 900px;}
.hero {padding: 1.1rem 1.4rem; border-radius: 16px; background: linear-gradient(135deg,#0f766e 0%,#15803d 100%); color: white; margin-bottom: 1rem;}
.hero h1 {margin: 0; font-size: 2.1rem; color: white;} .hero p {margin: .2rem 0 0 0; opacity: .92;}
.verdict {padding: 1rem 1.2rem; border-radius: 14px; color: white; margin-bottom: .6rem;}
.verdict .big {font-size: 1.9rem; font-weight: 700; line-height: 1.2;} .verdict .small {opacity: .93;}
.pill {display:inline-block; padding: 2px 10px; border-radius: 999px; background: rgba(255,255,255,.22); font-size: .85rem; margin-top: .3rem;}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the model")
def get_model(changed_at):          # reloaded only when model.pt changes
    return load_model(MODEL_FILE)


# ------------------------------------------------------------------ explainability: Grad-CAM
def grad_cam(model, image, target):
    """Heat map of the pixels that pushed ONE network of the ensemble towards class `target` (Grad-CAM)."""
    net, name = (model.members[0], model.names[0]) if isinstance(model, Ensemble) else (model, None)
    layer = net.layer4 if hasattr(net, "layer4") else net.features
    store = {}

    def hook(_, __, out):
        store["act"] = out
        out.register_hook(lambda g: store.__setitem__("grad", g))

    handle = layer.register_forward_hook(hook)
    try:
        size = getattr(model, "size", 256)
        x = make_eval_transform(size)(image).unsqueeze(0)
        with torch.enable_grad():
            net.eval()
            net.zero_grad()
            net(x)[0, target].backward()
    finally:
        handle.remove()
    w = store["grad"].mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((w * store["act"]).sum(1, keepdim=True)).detach()
    cam = torch.nn.functional.interpolate(cam, size=image.size[::-1], mode="bilinear", align_corners=False)[0, 0].numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    heat = np.stack([np.clip(1.5 - abs(4 * cam - 3), 0, 1), np.clip(1.5 - abs(4 * cam - 2), 0, 1), np.clip(1.5 - abs(4 * cam - 1), 0, 1)], -1)
    base = np.asarray(image, dtype=np.float32) / 255
    return Image.fromarray((255 * (0.55 * base + 0.45 * heat)).astype(np.uint8))


def try_page(model):
    st.subheader("Which bin?")
    st.caption("Take a photo of one piece of waste, on a plain background if you can, and let the model decide.")
    source = st.radio("Photo", ["Upload", "Camera"], horizontal=True, label_visibility="collapsed")
    file = st.file_uploader("Choose a photo", type=["jpg", "jpeg", "png"]) if source == "Upload" else st.camera_input("Take a photo")
    if file is None:
        return
    image = ImageOps.exif_transpose(Image.open(file)).convert("RGB")        # phone photos: put them upright
    image.thumbnail((1024, 1024))
    with st.spinner("Looking at it from 8 angles"):
        probs = predict(model, [image])[0]
    order = probs.argsort(descending=True).tolist()
    best, second = CLASSES[order[0]], CLASSES[order[1]]
    p1, p2 = probs[order[0]].item(), probs[order[1]].item()

    left, right = st.columns([1, 1.15])
    left.image(image, width="stretch")
    if p1 >= NOT_SURE:
        bin_name, color, tip = BINS[best]
        right.markdown(f"<div class='verdict' style='background:{color}'><div class='small'>It looks like</div>"
                       f"<div class='big'>{EMOJI[best]} {best.capitalize()}</div>"
                       f"<span class='pill'>{p1:.0%} sure</span><br><div class='small' style='margin-top:.5rem'>"
                       f"<b>→ {bin_name}</b><br>{tip}</div></div>", unsafe_allow_html=True)
    else:
        right.markdown(f"<div class='verdict' style='background:#6b7280'><div class='small'>I am not sure</div>"
                       f"<div class='big'>{EMOJI[best]} {best.capitalize()} or {EMOJI[second]} {second}?</div>"
                       f"<span class='pill'>{p1:.0%} vs {p2:.0%}</span><div class='small' style='margin-top:.5rem'>"
                       f"Try another angle or better light. If in doubt, leave it in the general waste: "
                       f"a wrong item spoils a whole recycling bin.</div></div>", unsafe_allow_html=True)
    right.bar_chart(pd.Series(probs.tolist(), index=[c.capitalize() for c in CLASSES]), horizontal=True, height=220)

    with st.expander("Why? Show where the model looked (Grad-CAM)"):
        try:
            st.image(grad_cam(model, image, order[0]), caption="Red = the pixels that mattered most for this answer", width="stretch")
        except Exception as e:          # the explanation must never break the app
            st.info(f"Heat map not available ({type(e).__name__}).")


def about_page():
    st.subheader("How we built it")
    path = Path("ABOUT.md")
    st.markdown(path.read_text(encoding="utf8") if path.exists() else "Write your story in ABOUT.md.")
    if RESULTS_FILE.exists():
        rows = [json.loads(line) for line in RESULTS_FILE.read_text().splitlines() if line.strip()]
        table = pd.DataFrame({"experiment": [r["tag"] for r in rows],
                              "cross-val. accuracy": [f"{r['cv']:.1%}" for r in rows],
                              "± std over folds": [f"{r['std']:.1%}" for r in rows]})
        st.markdown("**Every experiment we ran** (5-fold cross-validation on the 500 training images, the real logged numbers):")
        st.dataframe(table, hide_index=True, width="stretch")


# ------------------------------------------------------------------ submission page
def model_version():
    return hashlib.md5(MODEL_FILE.read_bytes()).hexdigest()


def predict_test_set(model):
    files = sorted(TEST_FOLDER.glob("*.jpg"))
    if TEST_CACHE.exists():         # computed offline with the same model.pt (python predict_test.py): instant
        cache = torch.load(TEST_CACHE)
        if cache["model_md5"] == model_version() and cache["ids"] == [f.stem for f in files]:
            return pd.DataFrame({"id": cache["ids"], "prediction": [CLASSES[k] for k in cache["probs"].argmax(dim=1).tolist()]})
    names, bar = [], st.progress(0.0, "Looking at the test images")
    for i in range(0, len(files), 16):
        images = [Image.open(f).convert("RGB") for f in files[i:i + 16]]
        names += [CLASSES[k] for k in predict(model, images).argmax(dim=1).tolist()]
        bar.progress(len(names) / len(files), f"{len(names)} of {len(files)} images")
    bar.empty()
    return pd.DataFrame({"id": [f.stem for f in files], "prediction": names})


def show_error(e):
    st.error("\n\n".join([str(e), *[f"- {d}" for d in e.details]]))


def submit_page(model, version):
    st.header("Send our predictions")
    pin = api.get_secret("APP_PIN")
    if not pin:
        st.warning("Choose an APP_PIN in your .env file (or in the Secrets box online): it keeps visitors off this page.")
        return
    if not st.session_state.get("unlocked"):
        with st.form("pin"):
            typed = st.text_input("Team PIN", type="password")
            if st.form_submit_button("Enter"):
                if hmac.compare_digest(typed.encode(), pin.encode()):
                    st.session_state.unlocked = True
                    st.rerun()
                time.sleep(1)
                st.error("Wrong PIN.")
        return

    if st.button("Check our token"):
        try:
            team = api.check_team()
            st.success(f"Hello {team['team']}. Submissions are {'open' if team['phase'] == 'open' else 'closed'}, "
                       f"{team['attempts_left']} attempts left.")
        except api.ApiError as e:
            show_error(e)

    if model is None:
        return
    if st.button("1. Predict the test images"):
        st.session_state.table, st.session_state.table_version = predict_test_set(model), version
    table = st.session_state.get("table")
    if table is None:
        return
    if st.session_state.table_version != version:
        st.warning("Your model has changed: predict the test images again.")
        return
    csv_text = table.to_csv(index=False)
    st.write("Images per class:", table["prediction"].value_counts().reindex(CLASSES, fill_value=0).to_frame("images").T)
    st.download_button("Download the CSV", csv_text, "submission.csv", "text/csv")

    already_sent = st.session_state.get("sent") == csv_text
    if st.button("2. Send to the leaderboard (uses 1 attempt)", type="primary", disabled=already_sent):
        try:
            with st.spinner("Sending"):
                st.session_state.result = api.submit(csv_text)
            st.session_state.sent = csv_text
            st.rerun()
        except api.ApiError as e:
            show_error(e)
    if already_sent:
        r = st.session_state.result
        st.success(r["message"])
        for column, name, value in zip(st.columns(4), ["Score", "Best score", "Rank", "Attempts left"],
                                       [f"{r['score']:.1%}", f"{r['best_score']:.1%}", r["rank"], r["attempts_left"]]):
            column.metric(name, value)


# ------------------------------------------------------------------ the app
st.markdown("<div class='hero'><h1>♻️ Smart Bin</h1><p>Point at some waste: cardboard, glass, metal, paper or plastic. "
            "I tell you which bin it goes in.</p></div>", unsafe_allow_html=True)
model, version = None, None
if MODEL_FILE.exists():
    version = MODEL_FILE.stat().st_mtime
    model = get_model(version)
else:
    st.info("No model yet. Run: python train.py")

try_tab, about_tab, submit_tab = st.tabs(["Try it", "About", "Submit"])
with try_tab:
    if model is not None:
        try_page(model)
with about_tab:
    about_page()
with submit_tab:
    submit_page(model, version)
