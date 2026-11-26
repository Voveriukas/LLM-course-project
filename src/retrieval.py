from pathlib import Path
import json

import numpy as np
import ollama

CHUNKS_FILE = Path("data/processed/chunks.jsonl")
EMBEDDINGS_FILE = Path("data/processed/embeddings.npy")

EMBEDDING_MODEL = "embeddinggemma"
TOP_K = 5


def load_chunks():
    chunks = []

    with CHUNKS_FILE.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if line:
                chunks.append(json.loads(line))

    return chunks


def embed_query(query: str):
    prefixed_query = f"task: search result | query: {query}"

    response = ollama.embed(
        model=EMBEDDING_MODEL,
        input=prefixed_query,
    )

    return np.array(
        response["embeddings"][0],
        dtype=np.float32,
    )


def retrieve(query, chunks, embeddings, top_k=TOP_K):
    query_embedding = embed_query(query)

    # EmbeddingGemma embeddings from Ollama are normalized.
    # Cosine similarity therefore equals the dot product.
    scores = embeddings @ query_embedding

    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []

    for index in top_indices:
        results.append(
            {
                "score": float(scores[index]),
                "chunk": chunks[index],
            }
        )

    return results


def print_results(results):
    print()

    for rank, result in enumerate(results, start=1):
        chunk = result["chunk"]

        print("=" * 80)
        print(f"RESULT {rank}")
        print(f"Similarity: {result['score']:.4f}")
        print(f"Source: {chunk['source']}")
        print(f"PDF page: {chunk['pdf_page']}")
        print(f"Slide number: {chunk['slide_number']}")
        print(f"Chunk ID: {chunk['chunk_id']}")
        print()
        print(chunk["text"])
        print()


def main():
    chunks = load_chunks()
    embeddings = np.load(EMBEDDINGS_FILE)

    if len(chunks) != len(embeddings):
        raise ValueError(
            "Chunk count and embedding count do not match. "
            f"Chunks: {len(chunks)}, embeddings: {len(embeddings)}"
        )

    print(f"Loaded {len(chunks)} chunks")
    print(f"Embeddings shape: {embeddings.shape}")
    print()
    print("Retrieval ready.")
    print("Type /exit to quit.")

    while True:
        query = input("\nQuestion: ").strip()

        if query.lower() in {"/exit", "/quit"}:
            break

        if not query:
            continue

        results = retrieve(
            query,
            chunks,
            embeddings,
        )

        print_results(results)


if __name__ == "__main__":
    main()
