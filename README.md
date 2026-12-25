# Tomato Leaf Disease Classification Using ANN and CNN

Deep Learning course project.

We classify tomato leaf images into 10 classes (9 diseases + healthy) using the PlantVillage dataset. We train a simple ANN as a baseline, then a CNN, then ResNet18 with transfer learning, and compare them.

## Dataset

PlantVillage (original color images), tomato classes only: 18,160 images, 10 classes.
Source: https://github.com/spMohanty/PlantVillage-Dataset

The images are split into train / validation / test (70% / 15% / 15%). The split is done by leaf: photos of the same leaf stay in the same set, to avoid data leakage. Only about 63% of the images could be matched to a leaf with `leaf-map.json`, so a small leakage risk remains.

| Set | Images |
|---|---|
| Train | 12,708 |
| Validation | 2,730 |
| Test | 2,722 |

The images are not included in this repository because of their size.

## Models

| Model | Input size | Notes |
|---|---|---|
| ANN | 64x64 | Flatten + 2 hidden layers (512 neurons) |
| CNN | 64x64 | 3 conv blocks (Conv, BatchNorm, ReLU, MaxPool) + Dropout |
| ResNet18 | 128x128 | Pretrained on ImageNet, only the last layer is trained |

## Results (test set)

| Model | Accuracy | Macro F1 |
|---|---|---|
| ANN | | |
| CNN | | |
| ResNet18 | | |

(Add the confusion matrices and accuracy curves in the `images/` folder.)

## Files

- `tomato_ann_cnn.ipynb`: the notebook (data loading, training, evaluation)
- `app.py`: Streamlit demo
- `models/`: trained weights and class names
- `scripts/`: data preparation (leaf-level split)

## Run the demo

```
pip install -r requirements.txt
streamlit run app.py
```

## Credits

Mohanty, S. P., Hughes, D. P., Salathe, M. (2016). Using deep learning for image-based plant disease detection. Frontiers in Plant Science, 7. DOI: 10.3389/fpls.2016.01419
