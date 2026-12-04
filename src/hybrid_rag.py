"""
Hybrid RAG adapter.

Keeps the existing rag.py generation pipeline unchanged and replaces only
its retrieval step with the frozen 80% dense + 20% BM25 retriever.
"""

import numpy as np

import rag as dense_rag
from hybrid_retrieval import HybridRetriever
from retrieval import EMBEDDINGS_FILE, load_chunks


ALPHA = 0.8
TOP_K = 4

_cached_retriever = None
_cached_chunks_id = None
_cached_embeddings_id = None


def _get_retriever(chunks, embeddings):
    global _cached_retriever
    global _cached_chunks_id
    global _cached_embeddings_id

    chunks_id = id(chunks)
    embeddings_id = id(embeddings)

    if (
        _cached_retriever is None
        or _cached_chunks_id != chunks_id
        or _cached_embeddings_id != embeddings_id
    ):
        _cached_retriever = HybridRetriever(
            chunks,
            embeddings,
            alpha=ALPHA,
        )
        _cached_chunks_id = chunks_id
        _cached_embeddings_id = embeddings_id

    return _cached_retriever


def answer_question(
    question,
    chunks,
    embeddings,
):
    retriever = _get_retriever(
        chunks,
        embeddings,
    )

    if not hasattr(dense_rag, "retrieve"):
        raise AttributeError(
            "rag.py does not expose a global 'retrieve' function. "
            "The hybrid adapter expects rag.py to import retrieve "
            "from retrieval.py."
        )

    original_retrieve = dense_rag.retrieve

    def hybrid_retrieve(
        query,
        _chunks,
        _embeddings,
        top_k=TOP_K,
    ):
        return retriever.retrieve(
            query,
            top_k=top_k,
        )

    dense_rag.retrieve = hybrid_retrieve

    try:
        return dense_rag.answer_question(
            question,
            chunks,
            embeddings,
        )
    finally:
        dense_rag.retrieve = original_retrieve


def main():
    chunks = load_chunks()
    embeddings = np.load(
        EMBEDDINGS_FILE
    )

    print(
        f"Hybrid RAG ready: "
        f"{ALPHA:.0%} dense + "
        f"{1.0 - ALPHA:.0%} BM25, "
        f"top_k={TOP_K}"
    )
    print("Type /exit to quit.")

    while True:
        question = input(
            "\nQuestion: "
        ).strip()

        if question.lower() in {
            "/exit",
            "/quit",
        }:
            break

        if not question:
            continue

        answer, retrieved = answer_question(
            question,
            chunks,
            embeddings,
        )

        print()
        print("Retrieved:")

        for rank, result in enumerate(
            retrieved,
            start=1,
        ):
            chunk = result["chunk"]

            print(
                f"  S{rank}: "
                f"{chunk['chunk_id']} "
                f"(hybrid={result['score']:.4f})"
            )

        print()
        print("Answer:")
        print(answer)


if __name__ == "__main__":
    main()
