# Magazine Page Classifier & PDF Pipeline

Takes magazine issues as PDFs (one PDF, several PDFs, or a ZIP of PDFs, from a URL or a local path). It splits each issue into page images and labels every page as **cover**, **toc** (table of contents), **article** or **ads**. Each page is named after its own title, and consecutive pages that belong together are grouped, e.g. one article over pages 12–15. The result is one JSON file per batch.

```
python pipeline.py <pdf-or-zip url or path> [more ...]
```

---

## 1. How the project grew

The project started as a learning exercise. Each stage below fixed a weakness found in the stage before it.

| # | Stage | What was built | What we learned |
|---|---|---|---|
| 0 | **Foundations**: house-price regression | `ann.py`: a small neural network on 1,000 housing rows, compared with tree models | ANN R² **0.838**, Random Forest 0.805, Decision Tree 0.729. Gave the base workflow: scaling, early stopping, comparing models. |
| 1 | **Book-cover genres** | `prepare_data.py` straightens and shrinks 128 phone photos (6 genres). `cnn.py` fine-tunes MobileNetV2 (`book_cover_mobilenet.keras`). | Transfer learning works on very small datasets. Photo orientation (EXIF) has to be fixed before training. |
| 2 | **Switch to magazine pages** | `downloaddataset.py` fetches page images from JSON lists of URLs (2–4 s pause between downloads). Two models: a CNN from scratch (`cnn_keras.py`) and MobileNetV2 transfer learning with augmentation and class weights (`cnn.py` → `magContentTypePredictor.keras`). | The transfer-learning model became the main model. The dataset is small: 168 pages (ads 43, article 40, cover 50, toc 35). |
| 3 | **Honest predictions** | `predict_cnn.py`: if the top two classes are within 0.20 of each other, show both choices instead of picking one. | A model that is "not sure" is more useful than one that is confidently wrong. |
| 4 | **Rules on top of the CNN** | QR-code detector, OCR-based TOC rule, and a test of ad keywords. | See §4. QR codes were **rejected** as an ads rule. The TOC rule was tuned to **26/35 found with 0 false alarms**. Ad keywords are weak, because OCR reads very little text from ad pages. |
| 5 | **Use the whole issue, not single pages** | Rules for a whole batch: **one cover per issue = page 1**; TOC near the front. | Cover is page 1 in **47/50** issues, and no other class ever is. TOC is on pages 2–9 in **32/35**. These facts are stronger than any single-page signal. |
| 6 | **End-to-end pipeline** | `pipeline.py`: download → split → CNN + text in parallel → batch decisions → store → one JSON | First full test: **33/39 pages correct** (§5). |
| 7 | **Speed** | OCR reads only large text and the top strip (56 s → 8 s per page). Then the **PDF's own text layer** replaces OCR, which is kept only as a fallback. | The text layer existed on **175 of 180 pages** of a real issue and took **4.2 s for all 180 pages**, against about 25 min with OCR. It also gives exact font sizes and correct spelling. |
| 8 | **Grouped output** | Consecutive ads/TOC pages → one item. Consecutive article pages → split into separate articles at each new headline, unless a running header shows the page continues the same section. | The output is now one entry per article or section, instead of one per page. |

---

## 2. How the pipeline works

```
 URL / path ──► 1. INPUT ──► 2. ANALYSE ─────────────► 3. DECIDE ──► 4. STORE ──► 5. OUTPUT
                download      CNN (background thread)   batch rules   bucket       grouped JSON
                unzip         + page text (main)        per issue     + records    + dev print
                split pages     PDF text layer, or OCR
```

1. **Input.** Downloads each URL. A ZIP is unpacked and only its PDFs are used. Every page is rendered at 150 DPI with PyMuPDF, and its text layer is read in the same pass.
2. **Analyse.** The CNN scores all pages in a background thread, while page text is processed in the main thread:
   - **PDF text layer** (normal case): every line, with its exact font size and position, almost instantly.
   - **OCR fallback** (pages with fewer than 30 letters of PDF text, e.g. full-image ads or scans): easyocr finds all text boxes but reads only the large ones and the top strip, which is enough for the rules.
   - From the text, each page gets a **title** (its largest text), a **TOC flag**, the **size of its biggest heading**, and its **running-header text**.
3. **Decide.** For each issue:
   - **Page 1 is the cover.** No other page can be one.
   - **TOC rule** (pages 1–20): a TOC keyword written as a heading near the top of the page → toc.
   - Any other page the CNN calls "cover" gets its **next-best class**, with a +0.30 boost to "ads" if ad words or a QR code are found. A page that looks like a cover but isn't one is usually a full-page ad.
   - Otherwise the CNN's answer stands. Close calls get `needs_review: true`.
4. **Store.** Each page is saved as `Imagebucket/<batch>/<pdf>/<page>_<title>.jpg`. `store_image()` is the only function to replace for a real cloud bucket.
5. **Output.** Pages are grouped into items, saved to `Imagebucket/<batch>/result.json`, and a page/category table is printed.

### Decision rules and where their numbers come from

| Setting | Value | Evidence |
|---|---|---|
| `TOC_KEYS` | contents, in this issue, inside, index, sommaire, regulars, features | Added one at a time; each found more TOC pages with no false alarms |
| `MIN_SIMILAR` | 0.85 | Handles OCR misreads ("Contcnts", "COHTENTS"). At 0.80, two non-TOC pages were wrongly flagged. |
| `MIN_RATIO` | 1.2 | Heading only slightly bigger than body text. At 1.0, a cover was wrongly flagged. |
| `MAX_ABOVE` | 0.30 | "Before the main text": a fixed "top third of the page" would have missed TOCs whose heading sits mid-page under a photo |
| `COVER_MIN_FIRST` | 0.0 | The CNN scored one real cover at only 4%, so page 1 is always trusted |
| `START_RATIO` | 3.5 | Article headlines measured 5–14× body text; subheads and pull quotes about 2× |
| `GAP` | 0.20 | Top-2 classes closer than this → `needs_review` |

### Grouping pages into items

| Category | Rule |
|---|---|
| cover | Always on its own |
| ads, toc | Consecutive pages of the same category → one item |
| article | Consecutive pages join, **except** a page with a big headline (≥ 3.5× body text) near the top starts a new article. **Unless** its top strip repeats the current item's title as a running header (e.g. "CUTTING EDGE" on the second page of that section), in which case it continues. |

Any page of a different category ends the current item.

---

## 3. Output

```json
{
  "batch_id": "20261204_125443",
  "sources": ["https://.../issue.zip"],
  "total_pages": 39,
  "items": [
    {"source_pdf": "AWW_test", "category": "cover",   "page_range": "1",   "pages": [1],
     "title": "...", "images": [{"page": 1, "image_url": ".../001_<title>.jpg", "title": "..."}],
     "needs_review": false},
    {"source_pdf": "AWW_test", "category": "article", "page_range": "2-3", "pages": [2, 3],
     "title": "CUTTING EDGE", "images": [
        {"page": 2, "image_url": "...", "title": "CUTTING EDGE", "joined": "new set: heading 8.2x text size"},
        {"page": 3, "image_url": "...", "title": "Puzzle of the Milky Way's 'superbubbles'",
         "joined": "running header matches set title"}],
     "needs_review": false}
  ],
  "images": [
    {"source_pdf": "AWW_test", "page": 1, "category": "cover", "title": "...", "image_url": "...",
     "confidence": 0.93, "method": "batch: cover page", "cnn_prediction": "cover",
     "text_source": "pdf", "needs_review": false}
  ]
}
```

- `items` is the grouped result, the main output.
- `images` holds one record per page, for checking and debugging.
- `method` says **why** a category was chosen: `cnn`, `batch: cover page`, `ocr: 'contents' heading`, or `batch: not cover + QR code`.
- `joined` says why a page was added to its item or started a new one.

---

## 4. Evaluation

### TOC rule (on the 168 training pages, OCR text)

| Version | TOC found | Wrong hits on ads / article / cover |
|---|---|---|
| Exact keyword, heading ≥ 1.5× body | 18 / 35 | 0 |
| + more keywords (sommaire, regulars, features) | 24 / 35 | 0 |
| **Fuzzy match 0.85, heading ≥ 1.2×** (current) | **26 / 35** | **0** |

The other 9 TOC pages have no readable keyword: only a masthead, unreadable OCR, or a keyword in the wrong place. The CNN handles those.

### Signals that were tested and rejected or limited

| Signal | Result | Decision |
|---|---|---|
| QR code → ads | Found on 14/43 ads, but also 9/40 articles, 6/50 covers, 7/35 TOC | Only a **boost** for pages the CNN calls "cover" |
| Ad keywords (www, shop, save, …) | OCR reads a median of only 8 text boxes per ad page. Promo words appear on covers as often as on ads. | Only a boost, and the cover is already decided by page position |
| Page-number count for TOC | Not needed once fuzzy matching was added | Dropped |

### End-to-end pipeline test (2 issues rebuilt from dataset pages, 39 pages)

**33 / 39 correct.**

| Misses | Cause |
|---|---|
| 3 pages | Inside pages the dataset labels "cover" (supplement covers). The one-cover rule makes them ads **on purpose**. |
| 1 page | TOC whose "Contents" heading is hidden behind a photo. The CNN also said article. |
| 2 pages | CNN errors (one was flagged `needs_review`) |

> This score is optimistic: most of these pages were also in the CNN's training data. A real, unseen issue is the true test (§4, next table).

### Real issue (`AU_BHG_20261217_27012026.pdf`, 180 pages, unseen)

**Speed:** 180 pages in **3 min 47 s** in total.

| Step | Time |
|---|---|
| Rendering the 180 pages | 96 s (now the slowest step) |
| Text | 167 pages from the PDF text layer (instant), 13 by OCR (~8 s each) |
| CNN | ran in parallel with the text step |

**Quality: poor, and the CNN is the cause.** There are no true labels for this issue yet, but the result is clearly wrong:

| Category | Pages predicted | What's really there |
|---|---|---|
| toc | **61** (52 of them after page 20) | The real TOC is pages 6–7 (both correct) |
| ads | 85 | Many are recipe or feature pages, e.g. the verandah feature on pages 93–104 |
| article | 33 | Too few |
| cover | 1 | Correct |

36 pages were flagged `needs_review`.

- **The CNN doesn't generalise** from 168 training pages to a new magazine with its own design style.
- **The TOC rule didn't fire.** This issue's TOC has no "Contents" word: its heading is "January 2027". It is, though, a long list of lines starting with page numbers ("9 Win a cruise for two!", "26 Make frozen treats…"), which the PDF text layer gives exactly.

### Speed (CPU only, 4 cores)

| Method | Time per page | 180-page issue |
|---|---|---|
| easyocr, read all text | ~56 s | ~2.8 h |
| easyocr, find all boxes, read only large ones + top strip | ~8 s | ~25 min |
| **PDF text layer** (OCR only for pages without text) | ~0.02 s | **≈ 4 s for text** + rendering + CNN |

---

## 5. Known limitations

- **Small training set** (168 pages). The CNN is the weakest part, and most remaining errors are CNN errors.
- **Supplement or inside covers** are labelled ads or another class, because only page 1 can be the cover.
- **Mastheads drawn as images** (logos) aren't in the PDF text layer, so the cover title can be a cover line instead of the magazine name.
- **Ads in the middle of an article** split it into two items.
- **OCR fallback is slow** (~8 s/page) and misspells words, though fuzzy matching absorbs most of that.

## 6. Next steps

1. **Label the real BHG issue (180 pages) and retrain.** That one issue more than doubles the training data, and the real-issue test shows the CNN is the bottleneck.
2. **TOC only near the front:** a batch rule that rejects "toc" after about page 20 (the training data's TOCs were on pages 2–16). It would have fixed 52 pages in the BHG test.
3. **TOC by page-number list:** with the PDF text layer, count the lines that start with a page number. This catches TOCs that have no "Contents" heading.
4. **Use the TOC to split articles:** the TOC lists each feature's start page, which gives article boundaries directly.
5. Consider using text-layer features in the classifier (amount of text, font-size spread). Ads have little text and articles have dense text.
6. Tune `START_RATIO` and the running-header match on real PDF-text font sizes.
7. Speed up rendering (now the slowest step): render pages in parallel, or use a lower DPI.
8. Replace `store_image()` with a real bucket upload and expose `run_pipeline()` as a service.
9. Optional: allow an article to continue across an ad.

---

## 7. Files

| File | Purpose |
|---|---|
| `pipeline.py` | **The full pipeline** (sections 1–5) |
| `cnn.py` | Trains the MobileNetV2 page-type model → `magContentTypePredictor.keras` |
| `cnn_keras.py` / `predict_cnn_keras.py` | CNN from scratch (comparison model) → `magContentTypeCNN.keras` |
| `predict_cnn.py` | Single-image prediction + TOC rule playground |
| `downloaddataset.py` | Downloads training images from `MagBotData*.json` URL lists |
| `magazine_data/` | Training pages: `ads/ article/ cover/ toc/` |
| `test_mag_data/` | Test pages and the real test issue PDF |
| `prepare_data.py`, `data/`, `data_upright/`, `book_cover_mobilenet.keras` | Stage 1: book-cover genre classifier |
| `ann.py`, `notes ann.txt` | Stage 0: house-price regression |
| `Imagebucket/` | Dev stand-in for the storage bucket (pipeline output) |

**Requirements:** Python 3.12 venv with keras/tensorflow, easyocr (torch), opencv-python, pymupdf and requests. Runs on CPU.
