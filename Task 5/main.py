from pathlib import Path
import fitz  # PyMuPDF

# Set paths and resolution
BASE_DIR = Path(__file__).resolve().parent
PDF_DIR = BASE_DIR / "raw_pdfs"
OUT_DIR = BASE_DIR / "rendered_pages"
DPI = 200

zoom = DPI / 72
matrix = fitz.Matrix(zoom, zoom)
total_pages = 0

# Loop through all PDFs in sorted order
for pdf_path in sorted(PDF_DIR.glob("*.pdf")):
    tender_folder = OUT_DIR / pdf_path.stem
    tender_folder.mkdir(parents=True, exist_ok=True)

    with fitz.open(pdf_path) as doc:
        for i, page in enumerate(doc, start=1):
            pix = page.get_pixmap(matrix=matrix, alpha=False)
            pix.save(tender_folder / f"page_{i:03d}.png")
            total_pages += 1
        print(f"Rendered {len(doc)} pages for {pdf_path.name}")

print(f"Done! Rendered {total_pages} total pages to {OUT_DIR}")
