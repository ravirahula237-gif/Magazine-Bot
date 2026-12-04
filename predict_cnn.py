import os
import re
from difflib import SequenceMatcher
import cv2
import easyocr
import numpy as np
import keras

DATA_DIR = "magazine_data"                      # the folder the model was trained on
MODEL_FILE = "magContentTypePredictor.keras"

# class names = the subfolder names, sorted A-Z (the same order Keras used when training)
class_names = sorted(
    d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d))
)
print("Classes:", class_names)

IMAGE_PATH = "./test_mag_data/toc/1795415599979_AU_AWW_20261203_26132026_page_12_original.jpg"

TOC_KEYS = ["contents", "in this issue", "inside", "index", "sommaire", "regulars", "features"]
MIN_SIMILAR = 0.85  # how close an OCR word must be to a key (1.0 = exact). Catches misreads like "Contcnts"
MIN_RATIO = 1.2     # heading must be a little taller than normal text
MAX_ABOVE = 0.30    # at most 30% of the page's text may sit above the heading ("before the main text")

reader = easyocr.Reader(['en'], gpu=False)   # slow to create, so only once


def load_image(path):
    # cv2.imread fails on Windows paths with accents (e.g. "JeDécore"), so read the bytes ourselves
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def box_height(box):
    # box = [top-left, top-right, bottom-right, bottom-left], each [x, y]
    return box[2][1] - box[0][1]


def find_toc_key(text):
    """Return the TOC key that the text (nearly) contains, or None. Allows small OCR spelling mistakes."""
    words = re.findall(r"[a-z]+", text.lower())              # "CONTENTS =" -> ["contents"]
    for key in TOC_KEYS:
        n = len(key.split())                                  # "in this issue" is 3 words, so compare 3 at a time
        for i in range(len(words) - n + 1):
            chunk = " ".join(words[i:i + n])
            if SequenceMatcher(None, chunk, key).ratio() >= MIN_SIMILAR:
                return key
    return None


def is_toc(image, debug=False):
    """True if the page has a TOC keyword written as a big heading before the main text."""
    contents = reader.readtext(image)
    if not contents:
        return False

    median_h = np.median([box_height(box) for box, text, conf in contents])   # normal text size
    tops = [box[0][1] for box, text, conf in contents]                       # top y of every text box

    for box, text, conf in contents:
        if find_toc_key(text) is None:
            continue
        ratio = box_height(box) / median_h
        above = sum(t < box[0][1] for t in tops) / len(tops)   # share of text boxes higher on the page
        if debug:
            print(f"{text!r:30} ratio={ratio:.2f}  above={above:.0%}")
        if ratio >= MIN_RATIO and above <= MAX_ABOVE:
            return True
    return False


image = load_image(IMAGE_PATH)
print("is_toc ============", is_toc(image, debug=True))

# IMAGE = cv2.imread(IMAGE_PATH, cv2.IMREAD_GRAYSCALE)
# isAd = cv2.QRCodeDetector().detect(IMAGE)

# print('isAd============', isAd)

model = keras.models.load_model(MODEL_FILE)
n_outputs = model.output_shape[-1]
if n_outputs != len(class_names):
    raise ValueError(f"Model has {n_outputs} outputs but {DATA_DIR} has {len(class_names)} class folders. "
                     f"Retrain with Dense(len(class_names)) or check DATA_DIR.")

img = keras.utils.load_img(IMAGE_PATH, target_size=(224, 224))
x = np.expand_dims(keras.utils.img_to_array(img), axis=0)   # shape (1, 224, 224, 3)

probs = model.predict(x, verbose=0)[0]       # all 6 probabilities, e.g. [0.02 0.55 0.38 ...]


order = np.argsort(probs)[::-1]              # class numbers sorted from highest to lowest probability
for i in order:
    print(f"{class_names[i]:20} {probs[i]:.1%}")
GAP = 0.20
best = probs[order[0]]

options = [i for i in order if best - probs[i] <= GAP]

if len(options) == 1:
    print(f"Prediction: {class_names[options[0]]} ({best:.0%})")
else:
    print("Not sure, please choose:")
    for n, i in enumerate(options, start=1):
        print(f"  {n}. {class_names[i]} ({probs[i]:.0%})")

