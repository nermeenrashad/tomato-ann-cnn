import io
import json
from pathlib import Path

import pandas as pd
from PIL import Image
import streamlit as st
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision.models import resnet18

st.set_page_config(page_title="TomatoVision", page_icon="🍃", layout="wide")

st.markdown(
    """
    <style>
        .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
            background-color: #f6f9f6 !important;
            color: #15261b !important;
        }
        [data-testid="stHeader"] {
            background: transparent !important;
        }
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #163628 0%, #0f241b 100%) !important;
        }
        section[data-testid="stSidebar"] * {
            color: #e8f3ec !important;
        }
        .hero-card {
            background: linear-gradient(135deg, #2d6a4f 0%, #40916c 100%);
            color: #ffffff !important;
            padding: 28px 32px;
            border-radius: 14px;
            margin-bottom: 18px;
        }
        .hero-card h1, .hero-card p, .hero-card div {
            color: #ffffff !important;
        }
        div[data-testid="stMetric"] {
            background-color: #ffffff !important;
            border: 1px solid #cfe0d4 !important;
            border-radius: 12px;
            padding: 14px 16px !important;
        }
        div[data-testid="stMetric"] label,
        div[data-testid="stMetric"] [data-testid="stMetricValue"],
        div[data-testid="stMetric"] [data-testid="stMetricDelta"] {
            color: #15261b !important;
        }
        .stMarkdown, .stText, p, span, label, h1, h2, h3 {
            color: #15261b;
        }
        [data-testid="stFileUploaderDropzone"] {
            background-color: #ffffff !important;
            border: 1.5px dashed #2d6a4f !important;
            border-radius: 12px !important;
        }
        [data-testid="stFileUploaderDropzone"] * {
            color: #15261b !important;
        }
        [data-testid="stFileUploaderDropzone"] button {
            background-color: #2d6a4f !important;
            color: #ffffff !important;
            border: none !important;
        }
        [data-testid="stDataFrame"] {
            background-color: #ffffff !important;
            border: 1px solid #cfe0d4 !important;
            border-radius: 12px !important;
        }
        .gallery-caption {
            font-size: 0.82rem;
            color: #2d4736;
            text-align: center;
            margin-top: 4px;
            margin-bottom: 10px;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
OVERVIEW_DIR = BASE_DIR / "assets" / "overview"
IMG_SIZE = 64
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BENCHMARKS = {
    "ResNet18": {"acc": "95.96%", "f1": "0.9476", "size": 128, "file": "resnet18.pt", "note": "Fine-tuned layer4"},
    "CNN": {"acc": "94.60%", "f1": "0.9410", "size": 64, "file": "cnn.pt", "note": "Augmentation + best val"},
    "ANN": {"acc": "80.27%", "f1": "0.7368", "size": 64, "file": "ann.pt", "note": "Flattened baseline"},
}

TF_64 = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
])

TF_RES = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def build_model(name: str, n_classes: int) -> nn.Module:
    if name == "ANN":
        return nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * IMG_SIZE * IMG_SIZE, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, n_classes),
        )
    if name == "CNN":
        return nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(128 * 8 * 8, 256),
            nn.ReLU(),
            nn.Linear(256, n_classes),
        )
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, n_classes)
    return model


@st.cache_data
def load_classes() -> list[str]:
    raw = json.loads((MODELS_DIR / "class_names.json").read_text(encoding="utf-8"))
    return [c.replace("Tomato___", "") for c in raw]


@st.cache_resource
def load_single_model(name: str, n_classes: int) -> nn.Module:
    weights_path = MODELS_DIR / BENCHMARKS[name]["file"]
    model = build_model(name, n_classes)
    try:
        state = torch.load(weights_path, map_location=DEVICE, weights_only=True)
    except TypeError:
        state = torch.load(weights_path, map_location=DEVICE)
    model.load_state_dict(state)
    model.to(DEVICE).eval()
    return model


def predict_image(model: nn.Module, model_name: str, img: Image.Image, classes: list[str]):
    tfm = TF_RES if model_name == "ResNet18" else TF_64
    x = tfm(img).unsqueeze(0).to(DEVICE)
    with torch.inference_mode():
        probs = torch.softmax(model(x), dim=1).squeeze(0).cpu().tolist()
    top_idx = max(range(len(probs)), key=lambda i: probs[i])
    return classes[top_idx], probs[top_idx] * 100, probs


def get_overview_images() -> list[Path]:
    if not OVERVIEW_DIR.exists():
        return []
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    files = sorted([p for p in OVERVIEW_DIR.iterdir() if p.suffix.lower() in exts])
    return files[:10]


if not (MODELS_DIR / "class_names.json").exists():
    st.error("Missing models/class_names.json")
    st.stop()

class_names = load_classes()

with st.sidebar:
    st.markdown("### 🍃 TomatoVision")
    st.caption("LEAF INTELLIGENCE · v1.0")
    page = st.radio(
        "WORKSPACE",
        ["Overview", "Batch Analysis", "Model performance"],
        index=0,
        label_visibility="collapsed",
    )
    preload = st.checkbox("Preload all 3 models (faster switching)", value=False)
    if preload:
        for m_name in BENCHMARKS:
            if (MODELS_DIR / BENCHMARKS[m_name]["file"]).exists():
                load_single_model(m_name, len(class_names))

if page == "Overview":
    st.markdown(
        """
        <div class="hero-card">
            <div style="font-size:0.75rem;letter-spacing:1.5px;opacity:0.92;">PLANT HEALTH · INTELLIGENT ANALYTICS</div>
            <h1>Understand every leaf.</h1>
            <p>Tomato leaf disease classification across ANN, CNN, and ResNet18 on PlantVillage splits_clean.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total images", "18,160")
    c2.metric("Train / Val / Test", "12.7k / 2.7k / 2.7k")
    c3.metric("Classes", str(len(class_names)))
    c4.metric("Best accuracy", "95.96%")

    st.subheader("Sample tomato leaves")
    sample_files = get_overview_images()
    if sample_files:
        cols_per_row = 5 if len(sample_files) >= 6 else len(sample_files)
        for start in range(0, len(sample_files), cols_per_row):
            row_files = sample_files[start : start + cols_per_row]
            cols = st.columns(cols_per_row)
            for col, img_path in zip(cols, row_files):
                with col:
                    st.image(Image.open(img_path).convert("RGB"), use_container_width=True)
                    label = img_path.stem.replace("_", " ")
                    st.markdown(f'<div class="gallery-caption">{label}</div>', unsafe_allow_html=True)
    else:
        st.info("Add leaf images inside assets/overview/ (up to 10) to display them here.")

    st.subheader("Supported classes")
    st.write(", ".join(class_names))

elif page == "Batch Analysis":
    st.header("Batch Analysis")
    st.caption("Upload one or more leaf images, pick a model, and switch models on the same uploaded image.")

    top_left, top_right = st.columns([1.25, 1], gap="large")
    with top_left:
        uploaded_files = st.file_uploader(
            "Choose leaf image(s)",
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=True,
        )
    with top_right:
        model_name = st.radio("Classification model", ["ResNet18", "CNN", "ANN"], horizontal=True)

    if uploaded_files:
        st.session_state["uploaded_batch"] = [(f.name, f.getvalue()) for f in uploaded_files]

    batch = st.session_state.get("uploaded_batch", [])
    if not batch:
        st.info("Upload image(s) above to run predictions.")
    else:
        weight_file = MODELS_DIR / BENCHMARKS[model_name]["file"]
        if not weight_file.exists():
            st.error(f"Missing {weight_file.name} inside models/.")
            st.stop()

        model = load_single_model(model_name, len(class_names))
        names = [name for name, _ in batch]
        selected_name = st.selectbox("Inspect image (switch model anytime)", names)
        batch_dict = dict(batch)

        left, right = st.columns([1, 1.25], gap="large")
        selected_img = Image.open(io.BytesIO(batch_dict[selected_name])).convert("RGB")
        with left:
            st.image(selected_img, caption=f"{selected_name} · {model_name}", use_container_width=True)

        pred_label, pred_conf, probs = predict_image(model, model_name, selected_img, class_names)
        with right:
            st.metric(f"Prediction ({model_name})", pred_label, f"{pred_conf:.2f}% confidence")
            df_probs = pd.DataFrame({
                "Class": class_names,
                "Confidence (%)": [round(p * 100, 2) for p in probs],
            }).sort_values("Confidence (%)", ascending=False)
            st.dataframe(df_probs, use_container_width=True, hide_index=True)

        if len(batch) > 1:
            st.subheader(f"All uploaded images ({model_name})")
            rows = []
            for fname, raw_bytes in batch:
                im = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
                lbl, conf, _ = predict_image(model, model_name, im, class_names)
                rows.append({"Image": fname, "Model": model_name, "Prediction": lbl, "Confidence (%)": round(conf, 2)})
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

else:
    st.header("Model performance")
    rows = [
        {"Model": k, "Test Accuracy": v["acc"], "Macro F1": v["f1"], "Input": f"{v['size']}x{v['size']}", "Notes": v["note"]}
        for k, v in BENCHMARKS.items()
    ]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)