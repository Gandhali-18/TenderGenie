
import pymupdf
import json

try:
    with pymupdf.open("ML Lab.pdf") as pdf:

        inventory = []

        for page_index in range(pdf.page_count):
            page = pdf.load_page(page_index)

            width = page.rect.width
            height = page.rect.height

            has_text_layer = bool(page.get_text().strip())

            record = {
                "file": "ML Lab.pdf",
                "page": page_index + 1,
                "width": width,
                "height": height,
                "has_text_layer": has_text_layer
            }

            inventory.append(record)

        with open("inventory.json", "w", encoding="utf-8") as file:
            json.dump(inventory, file, indent=4)

    print("PDF inventory created successfully!")

except Exception as e:
    print(f"File could not be processed: {e}")
