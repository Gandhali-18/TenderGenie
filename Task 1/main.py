import pymupdf
import json
import os
import argparse
from typing import Any


def create_inventory(input_folder: str, output_file: str = "inventory.jsonl") -> None:

    if not os.path.isdir(input_folder):
        raise ValueError(f"Folder does not exist: {input_folder}")

    with open(output_file, "w", encoding="utf-8") as file:

        for filename in os.listdir(input_folder):

            if not filename.lower().endswith(".pdf"):
                continue

            pdf_path = os.path.join(input_folder, filename)

            try:
                with pymupdf.open(pdf_path) as pdf:

                    for page_index in range(pdf.page_count):

                        page = pdf.load_page(page_index)

                        record: dict[str, Any] = {
                            "file": filename,
                            "page": page_index + 1,
                            "width": page.rect.width,
                            "height": page.rect.height,
                            "has_text_layer": bool(page.get_text().strip()),
                            "error": None
                        }

                        file.write(json.dumps(record) + "\n")

                print(f"Processed successfully: {filename}")

            except Exception as e:

                error_record: dict[str, Any] = {
                    "file": filename,
                    "page": None,
                    "width": None,
                    "height": None,
                    "has_text_layer": None,
                    "error": str(e)
                }

                file.write(json.dumps(error_record) + "\n")

                print(f"Failed to process: {filename} - {e}")

    print(f"\nInventory created successfully: {output_file}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Create a PDF page inventory"
    )

    parser.add_argument(
        "input_folder",
        type=str,
        help="Path to the folder containing PDF files"
    )

    parser.add_argument(
        "--output",
        type=str,
        default="inventory.jsonl",
        help="Output JSONL file (default: inventory.jsonl)"
    )

    args = parser.parse_args()

    create_inventory(args.input_folder, args.output)
