from pathlib import Path
import json

import numpy as np
import ollama


INPUT_FILE = Path("data/processed/chunks.jsonl")
OUTPUT_FILE = Path("data/processed/embeddings.npy")

MODEL = "embeddinggemma"
BATCH_SIZE = 32


def load_chunks():
    chunks = []

    with INPUT_FILE.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if line:
                chunks.append(json.loads(line))

    return chunks


def main():
    chunks = load_chunks()

    print(f"Loaded {len(chunks)} chunks")
    print(f"Embedding model: {MODEL}")

    all_embeddings = []

    for start in range(0, len(chunks), BATCH_SIZE):
        end = min(start + BATCH_SIZE, len(chunks))

        batch = chunks[start:end]

        texts = [
            f"title: {chunk['source']} | text: {chunk['text']}"
            for chunk in batch
        ]

        response = ollama.embed(
            model=MODEL,
            input=texts,
        )

        all_embeddings.extend(
            response["embeddings"]
        )

        print(
            f"Embedded {end}/{len(chunks)}"
        )

    embeddings = np.array(
        all_embeddings,
        dtype=np.float32,
    )

    np.save(
        OUTPUT_FILE,
        embeddings,
    )

    print()
    print(f"Shape: {embeddings.shape}")
    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()