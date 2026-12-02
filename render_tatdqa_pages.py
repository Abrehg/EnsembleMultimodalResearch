"""
Renders the pages of TAT-DQA (next-tat/TAT-DQA, CC BY 4.0) that the reasoning stage's `tatdqa` source (R2T_MIX=v2, phase trm_ocr) reads.

Why: the Hub repository's page images (`tatdqa_docs_*.zip`, `<uid>_<page>.png`) are 224 x 224 thumbnails, unreadable for the OCR encoder; the full-resolution pages
exist only as PDFs inside the same zips. This script reads each PDF page that a training question refers to and writes `<uid>_<page>.png`, the page scaled to fit a
square of --size pixels (default 896, the OCR encoder's input size) on a white square, into --out. The reasoning stage reads that folder (R2T_TATDQA_PAGES).

Needs one PDF rasterizer: pypdfium2 (Apache-2.0 / BSD, `pip install pypdfium2`), else PyMuPDF (`fitz`), else pdf2image + poppler. The cluster's nodes are PowerPC
(ppc64le): a wheel may not exist there, so the easy route is to run this on a laptop (about 1.2 GB download, a few minutes) and copy the output folder to scratch:

    python render_tatdqa_pages.py --out /path/to/scratch/reasoning_to_text_data/tatdqa_pages

--cache is where the zip is kept (default: next to --out). Only the pages of the TRAIN questions are rendered (2,207 pages). The script only writes new files into --out
and skips a page that already exists, so it can be run again after a stop.
"""
import argparse
import io
import json
import os
import sys
import zipfile


def rasterizer():
    """(name, render(pdf_bytes, page_index, size) -> PIL image) of the first rasterizer that imports."""
    try:
        import pypdfium2 as pdfium

        def render(data, index, size):
            pdf = pdfium.PdfDocument(data)
            try:
                page = pdf[index]
                w, h = page.get_size()
                return page.render(scale=size / max(w, h)).to_pil()
            finally:
                pdf.close()
        return "pypdfium2", render
    except ImportError:
        pass
    try:
        import fitz

        def render(data, index, size):
            from PIL import Image
            doc = fitz.open(stream=data, filetype="pdf")
            page = doc[index]
            r = page.rect
            pix = page.get_pixmap(matrix=fitz.Matrix(size / max(r.width, r.height), size / max(r.width, r.height)))
            return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        return "PyMuPDF", render
    except ImportError:
        pass
    try:
        from pdf2image import convert_from_bytes

        def render(data, index, size):
            return convert_from_bytes(data, first_page=index + 1, last_page=index + 1, size=(size, size))[0]
        return "pdf2image", render
    except ImportError:
        pass
    raise SystemExit("no PDF rasterizer found: pip install pypdfium2 (or PyMuPDF, or pdf2image with poppler)")


def on_white_square(img, size):
    from PIL import Image
    img = img.convert("RGB")
    w, h = img.size
    scale = size / max(w, h)
    img = img.resize((max(1, round(w * scale)), max(1, round(h * scale))))
    canvas = Image.new("RGB", (size, size), (255, 255, 255))
    canvas.paste(img, (0, 0))
    return canvas


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", required=True, help="folder for <uid>_<page>.png")
    p.add_argument("--size", type=int, default=896)
    p.add_argument("--cache", default=None, help="folder for the downloaded zip and JSON (default: <out>/../tatdqa_download)")
    p.add_argument("--zip", default=None, help="an already downloaded tatdqa_docs_train.zip")
    p.add_argument("--json", default=None, help="an already downloaded tatdqa_dataset_train.json")
    p.add_argument("--limit", type=int, default=None, help="render only the first N pages (a quick check)")
    args = p.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    cache = args.cache or os.path.join(os.path.dirname(os.path.abspath(args.out)), "tatdqa_download")
    os.makedirs(cache, exist_ok=True)
    name, render = rasterizer()
    print(f"[tatdqa] rasterizer: {name}", flush=True)

    from huggingface_hub import hf_hub_download
    json_path = args.json or hf_hub_download("next-tat/TAT-DQA", "tatdqa_dataset_train.json", repo_type="dataset", cache_dir=cache)
    zip_path = args.zip or hf_hub_download("next-tat/TAT-DQA", "tatdqa_docs_train.zip", repo_type="dataset", cache_dir=cache)
    with open(json_path, encoding="utf-8") as f:
        wanted = sorted({(it["doc"]["uid"], int(it["doc"]["page"])) for it in json.load(f)})
    if args.limit:
        wanted = wanted[:args.limit]
    print(f"[tatdqa] {len(wanted)} pages to render into {args.out}", flush=True)

    done = skipped = failed = 0
    with zipfile.ZipFile(zip_path) as z:
        pdfs = {os.path.basename(n)[:-4]: n for n in z.namelist() if n.endswith(".pdf")}
        for uid, page in wanted:
            target = os.path.join(args.out, f"{uid}_{page}.png")
            if os.path.isfile(target):
                skipped += 1
                continue
            member = pdfs.get(uid)
            if member is None:
                failed += 1
                print(f"[tatdqa] no PDF for document {uid}", file=sys.stderr)
                continue
            try:
                img = on_white_square(render(z.read(member), page - 1, args.size), args.size)
                tmp = target + ".tmp"
                img.save(tmp, format="PNG")
                os.replace(tmp, target)
                done += 1
            except Exception as e:                                   # one unreadable PDF must not stop the other pages
                failed += 1
                print(f"[tatdqa] {uid} page {page}: {type(e).__name__}: {str(e)[:100]}", file=sys.stderr)
            if (done + skipped + failed) % 200 == 0:
                print(f"[tatdqa] {done} rendered, {skipped} already there, {failed} failed", flush=True)
    print(f"[tatdqa] done: {done} rendered, {skipped} already there, {failed} failed", flush=True)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
