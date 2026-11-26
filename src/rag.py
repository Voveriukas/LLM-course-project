import numpy as np
import ollama

from retrieval import (
    load_chunks,
    retrieve,
    EMBEDDINGS_FILE,
)

GENERATION_MODEL = "qwen3:8b"
TOP_K = 4


SYSTEM_PROMPT = """
You are an assistant for a university Large Language Models course.

Answer the user's question using only the supplied course-material excerpts.

Rules:
1. Do not use outside knowledge.
2. Every factual claim must be supported by the supplied excerpts.
3. Cite sources using their labels, for example [S1] or [S2].
4. If the excerpts do not contain enough information to answer the question,
   say: "I could not find this in the provided course materials."
5. Keep the answer clear and concise.
""".strip()


def build_context(results):
    blocks = []

    for i, result in enumerate(results, start=1):
        chunk = result["chunk"]

        source_label = f"S{i}"

        metadata = (
            f"[{source_label}] " f"{chunk['source']}, " f"PDF page {chunk['pdf_page']}"
        )

        if chunk["slide_number"] is not None:
            metadata += f", slide {chunk['slide_number']}"

        block = f"{metadata}\n" f"{chunk['text']}"

        blocks.append(block)

    return "\n\n".join(blocks)


def answer_question(
    question,
    chunks,
    embeddings,
):
    results = retrieve(
        question,
        chunks,
        embeddings,
        top_k=TOP_K,
    )

    context = build_context(results)

    user_prompt = f"""
                COURSE MATERIALS

                {context}

                QUESTION

                {question}

                Answer using only the course materials above.
                """.strip()

    response = ollama.chat(
        model=GENERATION_MODEL,
        messages=[
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ],
        think=False,
        stream=False,
        options={
            "temperature": 0,
            "seed": 2026,
            "num_ctx": 8192,
            "num_predict": 500,
        },
    )

    return response.message.content, results


def print_retrieval_debug(results):
    print("\nRetrieved material:")

    for i, result in enumerate(results, start=1):
        chunk = result["chunk"]

        location = f"{chunk['source']}, " f"PDF page {chunk['pdf_page']}"

        if chunk["slide_number"] is not None:
            location += f", slide {chunk['slide_number']}"

        print(f"  S{i}: {location} " f"(score={result['score']:.4f})")


def main():
    chunks = load_chunks()
    embeddings = np.load(EMBEDDINGS_FILE)

    if len(chunks) != len(embeddings):
        raise ValueError("Chunk count and embedding count do not match.")

    print(f"Loaded {len(chunks)} course-material chunks.")
    print(f"Generator: {GENERATION_MODEL}")
    print(f"Retriever: embeddinggemma, top-{TOP_K}")
    print()
    print("RAG assistant ready.")
    print("Type /exit to quit.")

    while True:
        question = input("\nQuestion: ").strip()

        if question.lower() in {
            "/exit",
            "/quit",
        }:
            break

        if not question:
            continue

        answer, results = answer_question(
            question,
            chunks,
            embeddings,
        )

        print("\nAnswer:")
        print(answer)

        print_retrieval_debug(results)


if __name__ == "__main__":
    main()
