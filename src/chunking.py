from pathlib import Path
import json
import re

INPUT_FILE = Path("data/processed/pages.jsonl")
OUTPUT_FILE = Path("data/processed/chunks.jsonl")


CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
FOOTER_PATTERN = re.compile(
    r"^Large Language Models\s*•.*$",
    re.IGNORECASE,
)


def clean_page(text: str, pdf_page: int):
    # Remove control characters produced by PDF equations.
    text = CONTROL_CHARS.sub(" ", text)

    raw_lines = text.splitlines()

    # Normalize whitespace while preserving line boundaries.
    lines = []
    for line in raw_lines:
        line = re.sub(r"[ \t]+", " ", line).strip()

        if line:
            lines.append(line)

    slide_number = None

    # Detect the common footer:
    #
    # Large Language Models • Lecture 05
    # 8
    
    for i in range(len(lines) - 1, -1, -1):
        if FOOTER_PATTERN.match(lines[i]):
            if i + 1 < len(lines):
                if re.fullmatch(r"\d{1,3}", lines[i + 1]):
                    slide_number = int(lines[i + 1])
                    del lines[i + 1]

            del lines[i]
            break

    cleaned_text = "\n".join(lines).strip()

    return cleaned_text, slide_number


def make_chunk_id(source: str, pdf_page: int):
    stem = Path(source).stem

    safe_stem = (
        re.sub(
            r"[^a-zA-Z0-9_-]+",
            "-",
            stem,
        )
        .strip("-")
        .lower()
    )

    return f"{safe_stem}_p{pdf_page:03d}"


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input file does not exist: {INPUT_FILE}")

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    chunks = []

    with INPUT_FILE.open(
        "r",
        encoding="utf-8",
    ) as f:
        for line in f:
            page = json.loads(line)

            source = page["source"]
            pdf_page = page["page"]

            cleaned_text, slide_number = clean_page(
                page["text"],
                pdf_page,
            )
            word_count = len(cleaned_text.split())

            if word_count < 15:
                continue

            if not cleaned_text:
                continue

            chunk = {
                "chunk_id": make_chunk_id(
                    source,
                    pdf_page,
                ),
                "source": source,
                "pdf_page": pdf_page,
                "slide_number": slide_number,
                "text": cleaned_text,
                "word_count": word_count,
            }

            chunks.append(chunk)

    with OUTPUT_FILE.open(
        "w",
        encoding="utf-8",
    ) as f:
        for chunk in chunks:
            f.write(
                json.dumps(
                    chunk,
                    ensure_ascii=False,
                )
                + "\n"
            )

    print(f"Created {len(chunks)} chunks")
    print(f"Saved to: {OUTPUT_FILE}")

    word_counts = [chunk["word_count"] for chunk in chunks]

    if word_counts:
        print(f"Smallest chunk: {min(word_counts)} words")
        print(f"Largest chunk: {max(word_counts)} words")
        print(f"Average chunk: " f"{sum(word_counts) / len(word_counts):.1f} words")


if __name__ == "__main__":
    main()
