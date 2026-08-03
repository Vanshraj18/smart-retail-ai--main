# %% [markdown]
# # 01 - Image Classifier Training
#
# This notebook/script covers Module A2 (Image Classification) end to end,
# including how to move from the bundled color-histogram demo classifier to a
# real MobileNetV2 transfer-learning model once you have a real dataset.
#
# Open this file directly in VS Code / Jupyter (the `# %%` markers create
# runnable notebook cells if you use the Jupyter or VS Code Python extension),
# or convert it with: `jupyter nbconvert --to notebook 01_image_classifier_training.py`

# %%
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from scripts.train_all_models import train_product_classifier  # noqa: E402

# %% [markdown]
# ## Baseline (ships working out of the box)
# Trains an SVM on HSV color-histogram features extracted from
# `data/products/<category>/*.png`. This is intentionally lightweight so the
# whole platform runs without a GPU or large dataset download.

# %%
train_product_classifier()

# %% [markdown]
# ## Upgrade path: MobileNetV2 transfer learning (recommended for real submission)
#
# 1. `pip install tensorflow` (not in requirements.txt by default -- it's a
#    large dependency, add it only when you're ready for this step).
# 2. Replace `data/products/` with a real dataset such as:
#      - Fashion-MNIST (https://github.com/zalandoresearch/fashion-mnist)
#      - Kaggle "Retail Product Checkout Dataset"
# 3. Use the sketch below as a starting point. It freezes the MobileNetV2
#    base and trains only a small classification head, which is fast even on
#    CPU for a handful of epochs.
#
# ```python
# import tensorflow as tf
# from tensorflow.keras.applications import MobileNetV2
# from tensorflow.keras import layers, models
#
# IMG_SIZE = (224, 224)
# NUM_CLASSES = 5  # shoes, bags, electronics, clothing, groceries
#
# train_ds = tf.keras.utils.image_dataset_from_directory(
#     "data/products", image_size=IMG_SIZE, batch_size=32, validation_split=0.2,
#     subset="training", seed=42,
# )
# val_ds = tf.keras.utils.image_dataset_from_directory(
#     "data/products", image_size=IMG_SIZE, batch_size=32, validation_split=0.2,
#     subset="validation", seed=42,
# )
#
# base_model = MobileNetV2(input_shape=IMG_SIZE + (3,), include_top=False, weights="imagenet")
# base_model.trainable = False  # freeze for fast transfer learning
#
# model = models.Sequential([
#     layers.Rescaling(1.0 / 255),
#     base_model,
#     layers.GlobalAveragePooling2D(),
#     layers.Dropout(0.2),
#     layers.Dense(NUM_CLASSES, activation="softmax"),
# ])
# model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
# model.fit(train_ds, validation_data=val_ds, epochs=10)
# model.save("models/product_classifier.h5")
# ```
#
# 4. Update `app/services/cv_service.py`'s `ProductClassifierService` to load
#    `product_classifier.h5` with `tf.keras.models.load_model(...)` and predict
#    on a resized/rescaled image tensor instead of the color-histogram feature
#    vector, and update `app/config.py`'s `PRODUCT_CLASSIFIER_PATH` extension.
