# ==========================================
# PREDICT a magazine page type with the CNN trained from scratch (cnn_keras.py)
# ==========================================

import os
import numpy as np
import keras

DATA_DIR = "magazine_data"                  # the folder the model was trained on
MODEL_FILE = "magContentTypeCNN.keras"      # saved by cnn_keras.py
IMG_SIZE = (224, 224)                       # must match IMG_SIZE in cnn_keras.py
GAP = 0.20                                  # show every class within 0.20 of the best one

# class names = the subfolder names, sorted A-Z (the same order Keras used when training)
class_names = sorted(
    d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d))
)
print("Classes:", class_names)

model = keras.models.load_model(MODEL_FILE)

n_outputs = model.output_shape[-1]
if n_outputs != len(class_names):
    raise ValueError(f"Model has {n_outputs} outputs but {DATA_DIR} has {len(class_names)} class folders. "
                     f"Retrain cnn_keras.py or check DATA_DIR.")

img = keras.utils.load_img("./test_mag_data/ads/1796012987620_515_Vol17No8_page_80_original.jpg",
                           target_size=IMG_SIZE)
x = np.expand_dims(keras.utils.img_to_array(img), axis=0)   # shape (1, 224, 224, 3)

probs = model.predict(x, verbose=0)[0]       # one probability per class, adding up to 1

order = np.argsort(probs)[::-1]              # class numbers sorted from highest to lowest probability
for i in order:
    print(f"{class_names[i]:20} {probs[i]:.1%}")

best = probs[order[0]]
options = [i for i in order if best - probs[i] <= GAP]

if len(options) == 1:
    print(f"Prediction: {class_names[options[0]]} ({best:.0%})")
else:
    print("Not sure, please choose:")
    for n, i in enumerate(options, start=1):
        print(f"  {n}. {class_names[i]} ({probs[i]:.0%})")
