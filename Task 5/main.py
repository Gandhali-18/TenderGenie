import argparse
from pathlib import Path

import fitz


BASE_DIR = Path(__file__).resolve().parent


def render_pdfs(pdf_dir: Path, out_dir: Path, dpi: int = 200) -> int:
    pdf_dir = pdf_dir.resolve()
    out_dir = out_dir.resolve()

    if not pdf_dir.is_dir():
        raise FileNotFoundError(f"PDF directory not found: {pdf_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    matrix = fitz.Matrix(dpi / 72, dpi / 72)
    rendered_count = 0

    for pdf_path in sorted(pdf_dir.glob("*.pdf"), key=lambda path: path.name.lower()):
        with fitz.open(pdf_path) as document:
            page_count = document.page_count
            tender_folder = out_dir / pdf_path.stem
            tender_folder.mkdir(parents=True, exist_ok=True)

            for page_index in range(page_count):
                page = document.load_page(page_index)
                pixmap = page.get_pixmap(matrix=matrix, alpha=False)
                output_file = tender_folder / f"page_{page_index + 1:03d}.png"
                pixmap.save(output_file)
                rendered_count += 1

        print(f"Rendered {page_count} pages for {pdf_path.name}")

    return rendered_count


def main() -> None:
    parser = argparse.ArgumentParser(description="Render tender PDF pages as PNG images.")
    parser.add_argument("--pdf-dir", type=Path, default=BASE_DIR / "raw_pdfs")
    parser.add_argument("--out-dir", type=Path, default=BASE_DIR / "rendered_pages")
    parser.add_argument("--dpi", type=int, default=200)
    args = parser.parse_args()

    if args.dpi < 72:
        parser.error("--dpi must be at least 72")

    count = render_pdfs(args.pdf_dir, args.out_dir, args.dpi)
    print(f"Rendered {count} pages to {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
