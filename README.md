# Tomato Leaf Disease Classification (ANN vs CNN vs ResNet18)

Classifying tomato leaf images into **10 classes** from the PlantVillage dataset (`splits_clean`) using PyTorch: **ANN**, **CNN**, and pretrained **ResNet18** with selective fine-tuning, plus a Streamlit dashboard.

## Dataset
- **Split:** 12,708 train / 2,730 val / 2,722 test (`splits_clean`)
- **Classes:** 10 tomato leaf classes (`Tomato___` prefix stripped in UI)

## Results (Test Set — 2,722 images)

| Model | Input Size | Test Accuracy | Macro F1 | Weights |
| :--- | :---: | :---: | :---: | :--- |
| **ANN** | 64×64 | **80.27%** | **0.7368** | `models/ann.pt` |
| **CNN** | 64×64 | **94.60%** | **0.9410** | `models/cnn.pt` |
| **ResNet18** | 128×128 | **95.96%** | **0.9476** | `models/resnet18.pt` |

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py