import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

from rag import answer_question
from retrieval import load_chunks, EMBEDDINGS_FILE


EVALUATION_DIR = Path("evaluation")
OUTPUT_DIR = Path("outputs")

REFUSAL_TEXT = "I could not find this in the provided course materials."
CITATION_RE = re.compile(r"\[S(\d+)\]")


def load_questions(split: str):
    path = EVALUATION_DIR / f"{split}_questions.json"

    if not path.exists():
        raise FileNotFoundError(f"Question file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        questions = json.load(f)

    if not isinstance(questions, list):
        raise ValueError(f"{path} must contain a JSON list.")

    return questions


def first_gold_rank(retrieved_chunk_ids, gold_chunks):
    if not gold_chunks:
        return None

    gold = set(gold_chunks)

    for rank, chunk_id in enumerate(retrieved_chunk_ids, start=1):
        if chunk_id in gold:
            return rank

    return None


def extract_citations(answer: str):
    return [int(x) for x in CITATION_RE.findall(answer)]


def evaluate_one(item, chunks, embeddings):
    started = time.perf_counter()

    answer, retrieved = answer_question(
        item["question"],
        chunks,
        embeddings,
    )

    latency_seconds = time.perf_counter() - started

    retrieved_records = []

    for rank, result in enumerate(retrieved, start=1):
        chunk = result["chunk"]

        retrieved_records.append(
            {
                "rank": rank,
                "chunk_id": chunk["chunk_id"],
                "source": chunk["source"],
                "pdf_page": chunk["pdf_page"],
                "slide_number": chunk["slide_number"],
                "score": result["score"],
            }
        )

    retrieved_ids = [
        record["chunk_id"]
        for record in retrieved_records
    ]

    gold_chunks = item.get("gold_chunks", [])
    rank = first_gold_rank(
        retrieved_ids,
        gold_chunks,
    )

    citations = extract_citations(answer)

    citation_labels_valid = all(
        1 <= citation <= len(retrieved_records)
        for citation in citations
    )

    answerable = item["answerable"]

    if answerable:
        retrieval_hit = rank is not None
        reciprocal_rank = (
            1.0 / rank
            if rank is not None
            else 0.0
        )
    else:
        retrieval_hit = None
        reciprocal_rank = None

    refused = (
        answer.strip() == REFUSAL_TEXT
    )

    return {
        "id": item["id"],
        "category": item["category"],
        "question": item["question"],
        "answerable": answerable,
        "gold_answer": item["gold_answer"],
        "gold_chunks": gold_chunks,

        "retrieved": retrieved_records,
        "retrieval_hit": retrieval_hit,
        "first_gold_rank": rank,
        "reciprocal_rank": reciprocal_rank,

        "answer": answer,
        "citations": citations,
        "citation_labels_valid": citation_labels_valid,
        "refused_exactly": refused,

        "latency_seconds": round(
            latency_seconds,
            3,
        ),

        # Fill these after reviewing the answer
        # against the gold answer and retrieved evidence.
        "manual_content_score": None,
        "manual_support": None,
        "manual_verdict": None,
        "manual_reason": "",
    }


def summarize(results):
    answerable = [
        r for r in results
        if r["answerable"]
    ]

    unanswerable = [
        r for r in results
        if not r["answerable"]
    ]

    retrieval_hits = sum(
        1
        for r in answerable
        if r["retrieval_hit"]
    )

    mrr = (
        sum(
            r["reciprocal_rank"]
            for r in answerable
        )
        / len(answerable)
        if answerable
        else 0.0
    )

    correct_refusal_format = sum(
        1
        for r in unanswerable
        if r["refused_exactly"]
    )

    valid_citation_labels = sum(
        1
        for r in results
        if r["citation_labels_valid"]
    )

    mean_latency = (
        sum(
            r["latency_seconds"]
            for r in results
        )
        / len(results)
        if results
        else 0.0
    )

    by_category = {}

    for result in results:
        category = result["category"]

        row = by_category.setdefault(
            category,
            {
                "count": 0,
                "answerable": 0,
                "retrieval_hits": 0,
            },
        )

        row["count"] += 1

        if result["answerable"]:
            row["answerable"] += 1

            if result["retrieval_hit"]:
                row["retrieval_hits"] += 1

    return {
        "questions": len(results),
        "answerable_questions": len(answerable),
        "unanswerable_questions": len(unanswerable),

        "retrieval_hit_count": retrieval_hits,
        "retrieval_hit_rate": (
            retrieval_hits / len(answerable)
            if answerable
            else None
        ),
        "mrr_at_k": mrr,

        "exact_refusals_on_unanswerable": (
            correct_refusal_format
        ),
        "exact_refusal_rate": (
            correct_refusal_format
            / len(unanswerable)
            if unanswerable
            else None
        ),

        "valid_citation_label_count": (
            valid_citation_labels
        ),
        "valid_citation_label_rate": (
            valid_citation_labels
            / len(results)
            if results
            else None
        ),

        "mean_latency_seconds": round(
            mean_latency,
            3,
        ),

        "by_category": by_category,
    }


def print_summary(summary):
    print()
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)

    print(
        f"Questions: "
        f"{summary['questions']}"
    )

    print(
        f"Answerable: "
        f"{summary['answerable_questions']}"
    )

    print(
        f"Unanswerable: "
        f"{summary['unanswerable_questions']}"
    )

    if summary["retrieval_hit_rate"] is not None:
        print(
            "Retrieval hit@k: "
            f"{summary['retrieval_hit_count']}/"
            f"{summary['answerable_questions']} "
            f"({summary['retrieval_hit_rate']:.1%})"
        )

        print(
            f"MRR@k: "
            f"{summary['mrr_at_k']:.3f}"
        )

    if summary["exact_refusal_rate"] is not None:
        print(
            "Exact refusals on unanswerable: "
            f"{summary['exact_refusals_on_unanswerable']}/"
            f"{summary['unanswerable_questions']} "
            f"({summary['exact_refusal_rate']:.1%})"
        )

    print(
        "Citation labels valid: "
        f"{summary['valid_citation_label_count']}/"
        f"{summary['questions']} "
        f"({summary['valid_citation_label_rate']:.1%})"
    )

    print(
        "Mean latency: "
        f"{summary['mean_latency_seconds']:.3f}s"
    )

    print()
    print("By category:")

    for category, row in sorted(
        summary["by_category"].items()
    ):
        if row["answerable"]:
            retrieval = (
                f"{row['retrieval_hits']}/"
                f"{row['answerable']}"
            )
        else:
            retrieval = "-"

        print(
            f"  {category:14} "
            f"n={row['count']:2d} "
            f"retrieval={retrieval}"
        )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--set",
        choices=["dev", "test"],
        default="dev",
        help="Evaluation split to run.",
    )

    parser.add_argument(
        "--name",
        default="baseline_dense",
        help=(
            "Name used for the saved output, "
            "for example baseline_dense."
        ),
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional number of questions to run.",
    )

    args = parser.parse_args()

    questions = load_questions(args.set)

    if args.limit is not None:
        questions = questions[:args.limit]

    chunks = load_chunks()
    embeddings = np.load(EMBEDDINGS_FILE)

    if len(chunks) != len(embeddings):
        raise ValueError(
            "Chunk count and embedding count "
            f"do not match: "
            f"{len(chunks)} chunks vs "
            f"{len(embeddings)} embeddings."
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        f"Running {args.name} "
        f"on {args.set} set"
    )

    print(
        f"Questions: {len(questions)}"
    )

    results = []

    for index, item in enumerate(
        questions,
        start=1,
    ):
        print(
            f"[{index}/{len(questions)}] "
            f"{item['id']}: "
            f"{item['question']}"
        )

        result = evaluate_one(
            item,
            chunks,
            embeddings,
        )

        results.append(result)

        if result["answerable"]:
            status = (
                "HIT"
                if result["retrieval_hit"]
                else "MISS"
            )
            print(
                f"    retrieval: {status}, "
                f"rank={result['first_gold_rank']}"
            )
        else:
            print(
                "    unanswerable, "
                f"exact_refusal="
                f"{result['refused_exactly']}"
            )

    summary = summarize(results)

    output = {
        "system_name": args.name,
        "split": args.set,
        "summary": summary,
        "results": results,
    }

    output_path = (
        OUTPUT_DIR
        / f"{args.name}_{args.set}.json"
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            output,
            f,
            ensure_ascii=False,
            indent=2,
        )

    print_summary(summary)

    print()
    print(
        f"Saved: {output_path}"
    )

    print()
    print(
        "Next: manually score "
        "manual_content_score, manual_support, "
        "manual_verdict, and manual_reason "
        "in the saved JSON."
    )


if __name__ == "__main__":
    main()
