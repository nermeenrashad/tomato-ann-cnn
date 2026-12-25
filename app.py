import json

import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import torchvision.transforms.v2 as transforms
from PIL import Image
from torchvision.models import resnet18

st.set_page_config(page_title="Tomato Leaf Disease", page_icon="🍅")

with open("models/class_names.json") as f:
    class_names = json.load(f)
n_classes = len(class_names)
IMG_SIZE = 64


def build_ann():
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(3 * IMG_SIZE * IMG_SIZE, 512),
        nn.ReLU(),
        nn.Linear(512, 512),
        nn.ReLU(),
        nn.Linear(512, n_classes),
    )


def build_cnn():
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


def build_resnet():
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, n_classes)
    return model


small_trans = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToImage(),
    transforms.ToDtype(torch.float32, scale=True),
])

res_trans = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToImage(),
    transforms.ToDtype(torch.float32, scale=True),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


@st.cache_resource
def load_models():
    models = {}
    for name, build, path in [
        ("ANN", build_ann, "models/ann.pt"),
        ("CNN", build_cnn, "models/cnn.pt"),
        ("ResNet18", build_resnet, "models/resnet18.pt"),
    ]:
        model = build()
        model.load_state_dict(torch.load(path, map_location="cpu"))
        model.eval()
        models[name] = model
    return models


def predict(model, name, image):
    trans = res_trans if name == "ResNet18" else small_trans
    x = trans(image).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
    return probs


def pretty(name):
    return name.replace("Tomato___", "").replace("_", " ")


st.title("Tomato Leaf Disease Classification")
st.write("Upload a photo of a tomato leaf and compare the ANN, the CNN and ResNet18.")

models = load_models()
file = st.file_uploader("Leaf image", type=["jpg", "jpeg", "png"])

if file is not None:
    image = Image.open(file).convert("RGB")
    st.image(image, caption="Uploaded image", width=300)

    all_probs = {name: predict(model, name, image) for name, model in models.items()}

    rows = []
    for name, probs in all_probs.items():
        top = int(probs.argmax())
        rows.append({
            "Model": name,
            "Prediction": pretty(class_names[top]),
            "Confidence": f"{float(probs[top]) * 100:.1f}%",
        })
    st.subheader("Predictions")
    st.table(rows)

    choice = st.selectbox("Show the top 5 classes for:", list(models.keys()), index=1)
    probs = all_probs[choice]
    top5 = torch.topk(probs, 5)
    chart = pd.Series({pretty(class_names[int(i)]): float(p) for p, i in zip(top5.values, top5.indices)})
    st.bar_chart(chart)

st.caption("Educational project. The models were trained on PlantVillage lab images, "
           "so they may not work well on photos taken in the field.")
