
import pymupdf
import json
import os

input_folder = "raw_pdf"
output_file = "inventory.jsonl"

try:
    with open(output_file, "w", encoding="utf-8") as file:

        for filename in os.listdir(input_folder):

            if not filename.lower().endswith(".pdf"):
                continue

            pdf_path = os.path.join(input_folder, filename)

            try:
                with pymupdf.open(pdf_path) as pdf:

                    for page_index in range(pdf.page_count):

                        page = pdf.load_page(page_index)

                        record = {
                            "file": filename,
                            "page": page_index + 1,
                            "width": page.rect.width,
                            "height": page.rect.height,
                            "has_text_layer": bool(
                                page.get_text().strip()
                            )
                        }

                        file.write(json.dumps(record) + "\n")

                print(f"Processed successfully: {filename}")

            except Exception as e:
                print(f"File could not be processed: {filename} - {e}")

    print("\nPDF inventory created successfully!")

except Exception as e:
    print(f"Inventory creation failed: {e}")
