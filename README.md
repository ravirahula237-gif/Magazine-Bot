# Magazine-Bot
Magazine Segmentation

Splits magazine PDFs into pages and labels each page as **cover**, **toc**, **article** or **ads**. Each page is named after its title, and consecutive pages are grouped into articles or sections in one JSON output.

```
python pipeline.py <pdf-or-zip url or path> [more ...]
```

See **[PROJECT.md](PROJECT.md)** for how it works, how the project grew, and its evaluation.

---

## Book Cover Image Dataset (stage 1 of this project)

The `data/` folder structure comes from the Book Cover Image Dataset by Rex Jovakim Joseph (2026), licensed under Creative Commons Attribution 4.0 (CC BY 4.0). See `LICENSE.txt`.

Classes (128 JPG images in total): British_law_books (7), Fiction (23), History (22), Indian_bare_acts (29), Indian_law_books (36), Technical (11).

Citation: Joseph, Rex Jovakim. *Book Cover Image Dataset* (2026).
