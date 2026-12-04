"""
Magazine page pipeline: PDF(s) / ZIP of PDFs (URL or local path)  ->  categorised, named page images + one JSON.

    python pipeline.py <url-or-path> [<url-or-path> ...]

Sections
  1. INPUT    download the assets, unzip, split every PDF into page images
  2. ANALYSE  CNN prediction (background thread) and page text (main thread) run in parallel.
              Text comes from the PDF's own text layer (instant, exact font sizes); OCR only for pages
              without usable text. The text gives the page title, the TOC rule and article starts.
  3. DECIDE   batch rules per PDF: one cover (normally page 1), TOC rule, ads hints -> final category
  4. STORE    save each page into the bucket (dev: ./Imagebucket) named after its title, build its JSON record
  5. OUTPUT   combine all records into one JSON, save it, print category per page (dev)
"""
import json
import os
import re
import shutil
import sys
import tempfile
import time
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from urllib.parse import unquote, urlparse

import cv2
import easyocr
import keras
import numpy as np
import pymupdf
import requests

# ---------------------------------------------------------------- settings
MODEL_FILE = "magContentTypePredictor.keras"
CLASS_NAMES = ["ads", "article", "cover", "toc"]   # A-Z order, as Keras used when training
BUCKET_DIR = "Imagebucket"                         # dev stand-in for the real bucket

RENDER_DPI = 150          # page image quality saved to the bucket
OCR_MAX_SIDE = 1000       # OCR runs on a copy this size (rules were tuned on ~820 px pages)
MIN_PDF_LETTERS = 30      # fewer letters than this in the PDF text layer -> use OCR for that page
CNN_BATCH = 16

# TOC rule (tuned on magazine_data: 26/35 TOC found, 0 wrong)
TOC_KEYS = ["contents", "in this issue", "inside", "index", "sommaire", "regulars", "features"]
MIN_SIMILAR = 0.85        # how close an OCR word must be to a key (1.0 = exact)
MIN_RATIO = 1.2           # heading must be a little taller than normal text
MAX_ABOVE = 0.30          # at most 30% of the page's text may sit above the heading
TOC_RULE_MAX_PAGE = 20    # TOC pages sit near the front; don't apply the rule further in

# batch rules
COVER_MIN_FIRST = 0.0     # page 1 is always the cover (true for ~95% of issues; CNN can score it as low as 4%)
COVER_MIN_OTHER = 0.50    # if page 1 isn't, another page needs this much to be the cover
AD_WORDS = ["www", ".com", ".co.uk", "available", "showroom", "stockist", "terms",
            "find out", "order", "save", "buy", "shop", "offer", "sale", "scan"]
AD_BOOST = 0.30           # added to "ads" for a cover-looking page with QR / ad words
GAP = 0.20                # top-2 closer than this -> needs_review

# article sets: consecutive article pages are combined; a new set starts at a page with a big heading
START_RATIO = 3.5         # article start heading is this many times taller than body text (seen: 5-14x; subheads ~2x)
TOP_STRIP = 0.12          # top 12% of the page: where running headers ("CUTTING EDGE") sit
HEADER_SIMILAR = 0.80     # running header vs set title similarity -> same set
GROUP_RUNS = {"ads", "toc"}   # consecutive pages of these categories always form one item


# ================================================================ SECTION 1: INPUT
def download(url, folder):
    name = unquote(os.path.basename(urlparse(url).path)) or "download"
    path = os.path.join(folder, f"{uuid.uuid4().hex[:6]}_{name}")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(path, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    return path


def collect_pdfs(source, folder):
    """URL or local path of a PDF or ZIP -> list of local PDF paths."""
    path = download(source, folder) if source.startswith(("http://", "https://")) else source
    if zipfile.is_zipfile(path):
        pdfs = []
        with zipfile.ZipFile(path) as z:
            for member in z.namelist():
                if member.lower().endswith(".pdf") and not member.startswith("__MACOSX"):
                    out = os.path.join(folder, f"{uuid.uuid4().hex[:6]}_{os.path.basename(member)}")
                    with z.open(member) as src, open(out, "wb") as dst:   # basename only: no zip-slip
                        shutil.copyfileobj(src, dst)
                    pdfs.append(out)
        return sorted(pdfs)
    with open(path, "rb") as f:
        if f.read(5) != b"%PDF-":
            raise ValueError(f"Not a PDF or ZIP: {source}")
    return [path]


def pdf_text_lines(page):
    """Text lines from the PDF's own text layer, as [(box, text, conf)] like OCR gives,
    with the box height set to the font size. None if the page has no usable text (-> OCR)."""
    lines = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            if abs(line["dir"][1]) > 0.1:                      # skip vertical text (photo credits)
                continue
            spans = [s for s in line["spans"] if s["text"].strip() and s["size"] >= 3]
            if not spans:
                continue
            text = " ".join(s["text"].strip() for s in spans)
            size = max(s["size"] for s in spans)
            x0, y0, x1, _ = line["bbox"]
            lines.append(([[x0, y0], [x1, y0], [x1, y0 + size], [x0, y0 + size]], text, 1.0))
    letters = sum(ch.isalpha() for _, text, _ in lines for ch in text)
    return lines if letters >= MIN_PDF_LETTERS else None


def split_pdf(pdf_path, folder):
    """Render every page to a JPEG and read its text layer. Returns one dict per page."""
    pages = []
    doc_name = re.sub(r"^[0-9a-f]{6}_", "", os.path.splitext(os.path.basename(pdf_path))[0])
    with pymupdf.open(pdf_path) as doc:
        for i, page in enumerate(doc, start=1):
            pix = page.get_pixmap(dpi=RENDER_DPI, colorspace=pymupdf.csRGB, alpha=False)
            out = os.path.join(folder, f"{uuid.uuid4().hex[:8]}.jpg")
            pix.save(out, jpg_quality=90)
            pages.append({"doc": doc_name, "page": i, "work_path": out,
                          "pdf_lines": pdf_text_lines(page), "pdf_height": page.rect.height})
    return pages


def load_image(path):
    # imdecode instead of imread: works with any characters in Windows paths
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)   # BGR


# ================================================================ SECTION 2: ANALYSE (CNN + OCR in parallel)
def cnn_predict_all(pages, model):
    """Runs in a background thread: CNN probabilities for every page."""
    probs = []
    for start in range(0, len(pages), CNN_BATCH):
        batch = []
        for p in pages[start:start + CNN_BATCH]:
            rgb = cv2.cvtColor(load_image(p["work_path"]), cv2.COLOR_BGR2RGB)
            batch.append(cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_LINEAR))   # same as training
        probs.extend(model.predict(np.array(batch, dtype=np.float32), verbose=0))
    return probs


def fuzzy_contains(text, phrase, min_similar):
    """True if text contains phrase, allowing small OCR spelling mistakes ("CUTTING EDCE" ~ "cutting edge")."""
    words = re.findall(r"[a-z]+", text.lower())
    target = " ".join(re.findall(r"[a-z]+", phrase.lower()))
    n = len(target.split())
    if n == 0:
        return False
    for i in range(len(words) - n + 1):
        if SequenceMatcher(None, " ".join(words[i:i + n]), target).ratio() >= min_similar:
            return True
    return False


def find_toc_key(text):
    """The TOC key the text (nearly) contains, or None."""
    for key in TOC_KEYS:
        if fuzzy_contains(text, key, MIN_SIMILAR):
            return key
    return None


def has_letters(text, n):
    return len(re.findall(r"[A-Za-z]", text)) >= n


_reader = None


def get_reader():
    """easyocr is slow to start, so it is only created when a page actually needs OCR."""
    global _reader
    if _reader is None:
        _reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    return _reader


def page_features(heights, tops, read, page_h):
    """The rules, the same for PDF text and OCR text.
    heights / tops: of ALL text on the page;  read: [(box, text, conf)] of the text that was read."""
    result = {"is_toc": False, "toc_key": None, "title": "", "heading_ratio": 0.0, "top_texts": []}
    if not heights:
        return result
    median_h = np.median(heights)

    def ratio(box):
        return (box[2][1] - box[0][1]) / median_h

    def above(box):   # share of the page's text higher than this one
        return sum(t < box[0][1] for t in tops) / len(tops)

    # TOC rule: a TOC key, a bit bigger than normal text, before the main text
    for box, text, conf in read:
        key = find_toc_key(text)
        if key and ratio(box) >= MIN_RATIO and above(box) <= MAX_ABOVE:
            result.update(is_toc=True, toc_key=key)
            break

    # article start: size of the biggest real heading (3+ letters, so drop caps don't count) before the main text
    starts = [ratio(box) for box, text, conf in read
              if conf >= 0.3 and has_letters(text, 3) and above(box) <= MAX_ABOVE]
    result["heading_ratio"] = round(max(starts, default=0.0), 1)
    # running header: small text in the top strip, e.g. "CUTTING EDGE" on the 2nd page of that section
    result["top_texts"] = [text for box, text, conf in read
                           if box[0][1] < TOP_STRIP * page_h and has_letters(text, 4)]

    # title: the tallest readable text, plus other text of nearly the same size, top-to-bottom
    words = [(box, text) for box, text, conf in read if conf >= 0.3 and has_letters(text, 3)]
    if words:
        tallest = max(box[2][1] - box[0][1] for box, _ in words)
        line = [(box, text) for box, text in words if box[2][1] - box[0][1] >= 0.75 * tallest]
        line.sort(key=lambda bt: (bt[0][0][1], bt[0][0][0]))
        result["title"] = " ".join(t.strip() for _, t in line)[:80]
    return result


def text_layer_page(lines, page_h):
    """PDF text layer: every line is already read, with its exact font size."""
    result = page_features([box[2][1] - box[0][1] for box, _, _ in lines],
                           [box[0][1] for box, _, _ in lines], lines, page_h)
    result.update(source="pdf", full_text=" ".join(text for _, text, _ in lines))
    return result


def ocr_page(path):
    """OCR fallback. Find all text boxes, but only READ the bigger ones + the top strip
    (5x faster than reading everything). Boxes are kept for the ads check later."""
    reader = get_reader()
    img = load_image(path)
    scale = OCR_MAX_SIDE / max(img.shape[:2])
    if scale < 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    boxes = reader.detect(img)[0][0]                     # [[x_min, x_max, y_min, y_max], ...]
    read = []
    if boxes:
        median_h = np.median([b[3] - b[2] for b in boxes])
        big = [b for b in boxes if (b[3] - b[2]) >= MIN_RATIO * median_h]
        top = [b for b in boxes if b[2] < TOP_STRIP * grey.shape[0] and b not in big]
        if big + top:
            read = reader.recognize(grey, horizontal_list=big + top, free_list=[])
    result = page_features([b[3] - b[2] for b in boxes], [b[2] for b in boxes], read, grey.shape[0])
    result.update(source="ocr", grey=grey, boxes=boxes)
    return result


def analyse(pages, model):
    with ThreadPoolExecutor(max_workers=1) as pool:
        cnn_job = pool.submit(cnn_predict_all, pages, model)        # CNN in the background ...
        for n, p in enumerate(pages, start=1):                       # ... while text is read here
            if p["pdf_lines"]:
                p["ocr"] = text_layer_page(p["pdf_lines"], p["pdf_height"])
            else:
                t = time.time()
                p["ocr"] = ocr_page(p["work_path"])
                print(f"  OCR {p['doc']} p{p['page']} (no PDF text)  {time.time() - t:.1f}s", flush=True)
        n_ocr = sum(p["ocr"]["source"] == "ocr" for p in pages)
        print(f"  text: {len(pages) - n_ocr} pages from PDF text layer, {n_ocr} by OCR")
        for p, probs in zip(pages, cnn_job.result()):
            p["probs"] = probs


# ================================================================ SECTION 3: DECIDE (batch rules per PDF)
QR_DETECTORS = [cv2.QRCodeDetector(), cv2.QRCodeDetectorAruco()]
COVER, ADS = CLASS_NAMES.index("cover"), CLASS_NAMES.index("ads")


def has_qr(path):
    grey = cv2.cvtColor(load_image(path), cv2.COLOR_BGR2GRAY)
    for s in (1, 1.5, 2):
        img = grey if s == 1 else cv2.resize(grey, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
        if any(d.detect(img)[0] for d in QR_DETECTORS):
            return True
    return False


def ad_evidence(page):
    """Needs ALL the page's text. PDF text has it already; for OCR pages the small text is read only here."""
    ocr = page["ocr"]
    text = ocr.get("full_text")
    if text is None and ocr.get("boxes"):
        text = " ".join(t for _, t, _ in get_reader().recognize(ocr["grey"], horizontal_list=ocr["boxes"],
                                                                free_list=[]))
    if text:
        text = text.lower()
        hits = [w for w in AD_WORDS if w in text]
        if hits:
            return f"ad words: {', '.join(hits[:3])}"
    if has_qr(page["work_path"]):
        return "QR code"
    return None


def decide(doc_pages):
    """doc_pages = all pages of ONE pdf, in page order."""
    # 1. exactly one cover: page 1, unless the CNN is strongly against it
    cover_probs = [p["probs"][COVER] for p in doc_pages]
    if cover_probs[0] >= COVER_MIN_FIRST:
        cover_idx = 0
    else:
        best = int(np.argmax(cover_probs))
        cover_idx = best if cover_probs[best] >= COVER_MIN_OTHER else None

    for i, p in enumerate(doc_pages):
        probs = np.array(p["probs"], dtype=float)
        cnn_top = CLASS_NAMES[int(np.argmax(probs))]
        p["cnn_prediction"] = cnn_top

        if i == cover_idx:
            p.update(category="cover", confidence=float(probs[COVER]), method="batch: cover page")
            continue

        # 2. TOC rule (OCR) near the front of the magazine
        if p["ocr"]["is_toc"] and p["page"] <= TOC_RULE_MAX_PAGE:
            p.update(category="toc", confidence=1.0, method=f"ocr: '{p['ocr']['toc_key']}' heading")
            continue

        # 3. not the cover -> remove "cover"; a cover-looking page is often a full-page ad
        method = "cnn"
        probs[COVER] = 0.0
        if cnn_top == "cover":
            method = "batch: not cover"
            evidence = ad_evidence(p)
            if evidence:
                probs[ADS] += AD_BOOST
                method += f" + {evidence}"
        probs = probs / probs.sum()
        order = np.argsort(probs)[::-1]
        p.update(category=CLASS_NAMES[order[0]], confidence=float(probs[order[0]]), method=method,
                 needs_review=bool(probs[order[0]] - probs[order[1]] < GAP))


# ================================================================ SECTION 4: STORE
def slug(text):
    s = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:40].strip("_")
    return s or "untitled"


def store_image(local_path, key):
    """Dev: copy into ./Imagebucket. Swap this for a real bucket upload (return its URL)."""
    dest = os.path.join(BUCKET_DIR, key)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    shutil.copyfile(local_path, dest)
    return os.path.abspath(dest).replace("\\", "/")


def store(pages, batch_id):
    records = []
    for p in pages:
        key = f"{batch_id}/{slug(p['doc'])}/{p['page']:03d}_{slug(p['ocr']['title'])}.jpg"
        records.append({
            "source_pdf": p["doc"],
            "page": p["page"],
            "category": p["category"],
            "title": p["ocr"]["title"],
            "image_url": store_image(p["work_path"], key),
            "confidence": round(p["confidence"], 3),
            "method": p["method"],
            "cnn_prediction": p["cnn_prediction"],
            "text_source": p["ocr"]["source"],          # "pdf" text layer or "ocr"
            "needs_review": p.get("needs_review", False),
        })
    return records


# ================================================================ SECTION 5: OUTPUT
def same_set_header(set_title, top_texts):
    """A running header in the top strip that repeats the set's title -> the page continues that set."""
    return any(fuzzy_contains(set_title, t, HEADER_SIMILAR) or fuzzy_contains(t, set_title, HEADER_SIMILAR)
               for t in top_texts)


def combine_items(pages, records):
    """Combine consecutive pages of the same category into one item ("page_range": "2-4").
    ads / toc: every consecutive page joins.  cover: always alone.
    article: a new set starts at a page with a big heading near the top, unless its running header
    repeats the current set's title. A page of another category always ends the set."""
    items, current = [], None
    for p, r in zip(pages, records):
        page_ref = {"page": r["page"], "image_url": r["image_url"], "title": r["title"]}
        if current and current["source_pdf"] != r["source_pdf"]:
            current = None
        if r["category"] in GROUP_RUNS and current and current["category"] == r["category"]:
            page_ref["joined"] = f"next {r['category']} page"          # consecutive ads / toc pages: one item
            current["pages"].append(r["page"])
            current["images"].append(page_ref)
            current["page_range"] = f"{current['pages'][0]}-{r['page']}"
            current["needs_review"] = current["needs_review"] or r["needs_review"]
            continue
        if r["category"] != "article":
            current = {"source_pdf": r["source_pdf"], "category": r["category"], "page_range": str(r["page"]),
                       "pages": [r["page"]], "title": r["title"], "images": [page_ref],
                       "needs_review": r["needs_review"]}
            items.append(current)
            if r["category"] not in GROUP_RUNS:      # cover: always on its own
                current = None
            continue

        ocr = p["ocr"]
        starts = ocr["heading_ratio"] >= START_RATIO
        if current and current["category"] == "article":
            if same_set_header(current["title"], ocr["top_texts"]):
                page_ref["joined"] = "running header matches set title"
            elif not starts:
                page_ref["joined"] = "no new heading"
            if "joined" in page_ref:
                current["pages"].append(r["page"])
                current["images"].append(page_ref)
                current["page_range"] = f"{current['pages'][0]}-{r['page']}"
                current["needs_review"] = current["needs_review"] or r["needs_review"]
                continue

        page_ref["joined"] = f"new set: heading {ocr['heading_ratio']}x text size" if starts else "new set"
        current = {"source_pdf": r["source_pdf"], "category": "article", "page_range": str(r["page"]),
                   "pages": [r["page"]], "title": r["title"], "images": [page_ref],
                   "needs_review": r["needs_review"]}
        items.append(current)
    return items


def run_pipeline(sources):
    batch_id = time.strftime("%Y%m%d_%H%M%S")
    work = tempfile.mkdtemp(prefix="magpipe_")
    t0 = time.time()

    def took():
        return f"({time.time() - t0:.0f}s so far)"

    try:
        print("1. INPUT")
        pages = []
        for src in sources:
            for pdf in collect_pdfs(src, work):
                doc_pages = split_pdf(pdf, work)
                print(f"  {os.path.basename(pdf)}: {len(doc_pages)} pages")
                pages.extend(doc_pages)
        if not pages:
            raise ValueError("No PDF pages found")

        print(f"2. ANALYSE (CNN + text) {took()}")
        model = keras.models.load_model(MODEL_FILE)
        if model.output_shape[-1] != len(CLASS_NAMES):
            raise ValueError(f"Model has {model.output_shape[-1]} outputs, expected {len(CLASS_NAMES)}")
        analyse(pages, model)

        print(f"3. DECIDE {took()}")
        docs = {}
        for p in pages:
            docs.setdefault(p["doc"], []).append(p)
        for doc_pages in docs.values():
            decide(doc_pages)

        print(f"4. STORE {took()}")
        records = store(pages, batch_id)
        print(f"   done {took()}")
    finally:
        shutil.rmtree(work, ignore_errors=True)

    items = combine_items(pages, records)
    result = {"batch_id": batch_id, "sources": sources, "total_pages": len(records),
              "items": items,       # combined: article pages grouped into sets ("page_range": "2-4")
              "images": records}    # one record per page (details)
    out = os.path.join(BUCKET_DIR, batch_id, "result.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    # dev view: category per page
    print(f"5. OUTPUT  -> {out}")
    for doc in docs:
        print(f"\n  {doc}")
        print(f"  {'page':>4}  {'category':8}  {'conf':>5}  {'cnn said':8}  method / title")
        for r in (r for r in records if r["source_pdf"] == doc):
            flag = " (review)" if r["needs_review"] else ""
            print(f"  {r['page']:>4}  {r['category']:8}  {r['confidence']:5.0%}  {r['cnn_prediction']:8}  "
                  f"{r['method']}{flag} | {r['title']}")
        print(f"\n  items:")
        for it in (it for it in items if it["source_pdf"] == doc):
            how = "; ".join(f"p{i['page']} {i['joined']}" for i in it["images"] if "joined" in i)
            print(f"  {it['page_range']:>7}  {it['category']:8}  {it['title'][:40]:40}  {how}")
    return result


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python pipeline.py <pdf/zip url or path> [more ...]")
    run_pipeline(sys.argv[1:])
