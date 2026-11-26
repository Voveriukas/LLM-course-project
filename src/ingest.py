from pathlib import Path
import json

import fitz

RAW_DIR = Path("data/raw")
OUTPUT_FILE = Path("data/processed/pages.jsonl")


def extract_pdf(pdf_path: Path):
    document = fitz.open(pdf_path)

    pages = []

    for page_index, page in enumerate(document):
        text = page.get_text("text").strip()

        pages.append(
            {
                "source": pdf_path.name,
                "page": page_index + 1,
                "text": text,
            }
        )

    document.close()

    return pages


def main():
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    pdf_files = sorted(RAW_DIR.glob("*.pdf"))

    if not pdf_files:
        print(f"No PDFs found in {RAW_DIR}")
        return

    all_pages = []

    for pdf_path in pdf_files:
        print(f"Processing: {pdf_path.name}")

        pages = extract_pdf(pdf_path)

        print(f"  Extracted {len(pages)} pages")

        all_pages.extend(pages)

    with OUTPUT_FILE.open("w", encoding="utf-8") as f:
        for page in all_pages:
            f.write(json.dumps(page, ensure_ascii=False) + "\n")

    print()
    print(f"Processed {len(pdf_files)} PDFs")
    print(f"Extracted {len(all_pages)} pages")
    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
