# ==========================================
# PREPARE DATA: make upright, smaller copies of every photo
#   data/          → original phone photos (left untouched)
#   data_upright/  → upright copies, max 800px, used for training
# ==========================================

import os
from PIL import Image, ImageOps

SRC = "data"
DST = "data_upright"

for cls in sorted(os.listdir(SRC)):
    os.makedirs(os.path.join(DST, cls), exist_ok=True)
    for fname in os.listdir(os.path.join(SRC, cls)):
        img = Image.open(os.path.join(SRC, cls, fname))
        img = ImageOps.exif_transpose(img)        # apply the phone's hidden rotation note
        if img.width > img.height:                # still landscape → the book is sideways
            img = img.rotate(-90, expand=True)    # turn it 90° clockwise to stand it upright
        img = img.convert("RGB")
        img.thumbnail((800, 800))                 # shrink from 4096px; much faster to load
        img.save(os.path.join(DST, cls, fname), quality=90)
    print(f"{cls}: {len(os.listdir(os.path.join(DST, cls)))} images")
