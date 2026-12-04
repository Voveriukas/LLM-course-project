import argparse

import numpy as np

from bm25_retrieval import BM25Retriever
from retrieval import (
    EMBEDDINGS_FILE,
    embed_query,
    load_chunks,
)


TOP_K = 5
DEFAULT_ALPHA = 0.8


def min_max_normalize(scores):
    scores = np.asarray(scores, dtype=np.float32)

    minimum = float(scores.min())
    maximum = float(scores.max())

    if maximum == minimum:
        return np.zeros_like(scores)

    return (
        (scores - minimum)
        / (maximum - minimum)
    )


class HybridRetriever:
    def __init__(
        self,
        chunks,
        embeddings,
        alpha=DEFAULT_ALPHA,
    ):
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(
                "alpha must be between 0 and 1."
            )

        if len(chunks) != len(embeddings):
            raise ValueError(
                "Chunk count and embedding count "
                "do not match."
            )

        self.chunks = chunks
        self.embeddings = embeddings
        self.alpha = alpha
        self.bm25 = BM25Retriever(chunks)

    def get_scores(self, query):
        query_embedding = embed_query(query)

        dense_scores = (
            self.embeddings @ query_embedding
        )

        bm25_scores = np.array(
            [
                self.bm25.score_document(
                    query,
                    index,
                )
                for index in range(
                    len(self.chunks)
                )
            ],
            dtype=np.float32,
        )

        dense_normalized = min_max_normalize(
            dense_scores
        )

        bm25_normalized = min_max_normalize(
            bm25_scores
        )

        hybrid_scores = (
            self.alpha * dense_normalized
            + (1.0 - self.alpha)
            * bm25_normalized
        )

        return {
            "dense": dense_scores,
            "bm25": bm25_scores,
            "dense_normalized": dense_normalized,
            "bm25_normalized": bm25_normalized,
            "hybrid": hybrid_scores,
        }

    def retrieve(
        self,
        query,
        top_k=TOP_K,
    ):
        scores = self.get_scores(query)

        top_indices = np.argsort(
            scores["hybrid"]
        )[::-1][:top_k]

        results = []

        for index in top_indices:
            results.append(
                {
                    "score": float(
                        scores["hybrid"][index]
                    ),
                    "dense_score": float(
                        scores["dense"][index]
                    ),
                    "bm25_score": float(
                        scores["bm25"][index]
                    ),
                    "dense_normalized": float(
                        scores[
                            "dense_normalized"
                        ][index]
                    ),
                    "bm25_normalized": float(
                        scores[
                            "bm25_normalized"
                        ][index]
                    ),
                    "chunk": self.chunks[index],
                }
            )

        return results


def print_results(results, alpha):
    print()

    for rank, result in enumerate(
        results,
        start=1,
    ):
        chunk = result["chunk"]

        print("=" * 80)
        print(f"RESULT {rank}")
        print(
            f"Hybrid score: "
            f"{result['score']:.4f}"
        )
        print(
            f"Dense: "
            f"{result['dense_score']:.4f} "
            f"(normalized "
            f"{result['dense_normalized']:.4f})"
        )
        print(
            f"BM25: "
            f"{result['bm25_score']:.4f} "
            f"(normalized "
            f"{result['bm25_normalized']:.4f})"
        )
        print(
            f"Fusion: "
            f"{alpha:.2f} dense + "
            f"{1.0 - alpha:.2f} BM25"
        )
        print(f"Source: {chunk['source']}")
        print(
            f"PDF page: "
            f"{chunk['pdf_page']}"
        )
        print(
            f"Slide number: "
            f"{chunk['slide_number']}"
        )
        print(
            f"Chunk ID: "
            f"{chunk['chunk_id']}"
        )
        print()
        print(chunk["text"])
        print()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--alpha",
        type=float,
        default=DEFAULT_ALPHA,
        help=(
            "Dense retrieval weight. "
            "0 = BM25 only, "
            "1 = dense only."
        ),
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=TOP_K,
    )

    args = parser.parse_args()

    chunks = load_chunks()
    embeddings = np.load(
        EMBEDDINGS_FILE
    )

    retriever = HybridRetriever(
        chunks,
        embeddings,
        alpha=args.alpha,
    )

    print(
        f"Loaded {len(chunks)} chunks"
    )
    print(
        "Hybrid retrieval ready."
    )
    print(
        f"alpha={args.alpha:.2f}: "
        f"{args.alpha:.0%} dense, "
        f"{1.0 - args.alpha:.0%} BM25"
    )
    print("Type /exit to quit.")

    while True:
        query = input(
            "\nQuestion: "
        ).strip()

        if query.lower() in {
            "/exit",
            "/quit",
        }:
            break

        if not query:
            continue

        results = retriever.retrieve(
            query,
            top_k=args.top_k,
        )

        print_results(
            results,
            args.alpha,
        )


if __name__ == "__main__":
    main()
