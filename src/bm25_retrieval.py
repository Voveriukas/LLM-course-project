from collections import Counter
from pathlib import Path
import json
import math
import re


CHUNKS_FILE = Path("data/processed/chunks.jsonl")
TOP_K = 5
K1 = 1.5
B = 0.75


def tokenize(text: str):
    return re.findall(r"\w+", text.lower())


def load_chunks():
    chunks = []

    with CHUNKS_FILE.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if line:
                chunks.append(json.loads(line))

    return chunks


class BM25Retriever:
    def __init__(self, chunks, k1=K1, b=B):
        self.chunks = chunks
        self.k1 = k1
        self.b = b

        self.term_frequencies = [
            Counter(tokenize(chunk["text"]))
            for chunk in chunks
        ]

        self.document_lengths = [
            sum(counter.values())
            for counter in self.term_frequencies
        ]

        self.average_document_length = (
            sum(self.document_lengths)
            / len(self.document_lengths)
        )

        document_frequency = Counter(
            token
            for counter in self.term_frequencies
            for token in counter
        )

        document_count = len(chunks)

        self.idf = {
            token: math.log(
                (document_count - frequency + 0.5)
                / (frequency + 0.5)
                + 1
            )
            for token, frequency in document_frequency.items()
        }

    def score_document(self, query: str, index: int):
        score = 0.0
        query_tokens = tokenize(query)
        frequencies = self.term_frequencies[index]
        document_length = self.document_lengths[index]

        for token in query_tokens:
            if token not in frequencies:
                continue

            frequency = frequencies[token]
            denominator = (
                frequency
                + self.k1
                * (
                    1
                    - self.b
                    + self.b
                    * document_length
                    / self.average_document_length
                )
            )

            score += (
                self.idf[token]
                * frequency
                * (self.k1 + 1)
                / denominator
            )

        return score

    def retrieve(self, query: str, top_k=TOP_K):
        scored = [
            (self.score_document(query, index), index)
            for index in range(len(self.chunks))
        ]

        scored.sort(reverse=True)

        results = []

        for score, index in scored[:top_k]:
            results.append(
                {
                    "score": float(score),
                    "chunk": self.chunks[index],
                }
            )

        return results


def print_results(results):
    print()

    for rank, result in enumerate(results, start=1):
        chunk = result["chunk"]

        print("=" * 80)
        print(f"RESULT {rank}")
        print(f"BM25 score: {result['score']:.4f}")
        print(f"Source: {chunk['source']}")
        print(f"PDF page: {chunk['pdf_page']}")
        print(f"Slide number: {chunk['slide_number']}")
        print(f"Chunk ID: {chunk['chunk_id']}")
        print()
        print(chunk["text"])
        print()


def main():
    chunks = load_chunks()
    retriever = BM25Retriever(chunks)

    print(f"Loaded {len(chunks)} chunks")
    print(f"BM25 ready: k1={K1}, b={B}")
    print("Type /exit to quit.")

    while True:
        query = input("\nQuestion: ").strip()

        if query.lower() in {"/exit", "/quit"}:
            break

        if not query:
            continue

        results = retriever.retrieve(query)
        print_results(results)


if __name__ == "__main__":
    main()
