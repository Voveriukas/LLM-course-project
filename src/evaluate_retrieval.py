import argparse
import json
from pathlib import Path

import numpy as np

from bm25_retrieval import BM25Retriever
from hybrid_retrieval import min_max_normalize
from retrieval import (
    EMBEDDINGS_FILE,
    embed_query,
    load_chunks,
)


EVALUATION_DIR = Path("evaluation")
OUTPUT_DIR = Path("outputs")

DEFAULT_ALPHAS = [
    1.0,
    0.9,
    0.8,
    0.7,
    0.5,
    0.0,
]

TOP_K = 4


def load_questions(split):
    path = EVALUATION_DIR / f"{split}_questions.json"

    with path.open("r", encoding="utf-8") as f:
        questions = json.load(f)

    return questions


def first_gold_rank(retrieved_ids, gold_chunks):
    gold = set(gold_chunks)

    for rank, chunk_id in enumerate(
        retrieved_ids,
        start=1,
    ):
        if chunk_id in gold:
            return rank

    return None


def rank_indices(scores, top_k):
    return np.argsort(scores)[::-1][:top_k]


def evaluate_configuration(
    questions,
    chunks,
    query_score_cache,
    alpha,
    top_k,
):
    results = []

    for item in questions:
        if not item["answerable"]:
            continue

        scores = query_score_cache[item["id"]]

        dense_norm = scores["dense_normalized"]
        bm25_norm = scores["bm25_normalized"]

        hybrid = (
            alpha * dense_norm
            + (1.0 - alpha) * bm25_norm
        )

        indices = rank_indices(
            hybrid,
            top_k,
        )

        retrieved_ids = [
            chunks[index]["chunk_id"]
            for index in indices
        ]

        rank = first_gold_rank(
            retrieved_ids,
            item["gold_chunks"],
        )

        results.append(
            {
                "id": item["id"],
                "category": item["category"],
                "question": item["question"],
                "gold_chunks": item["gold_chunks"],
                "retrieved_chunk_ids": retrieved_ids,
                "first_gold_rank": rank,
                "hit": rank is not None,
                "reciprocal_rank": (
                    1.0 / rank
                    if rank is not None
                    else 0.0
                ),
            }
        )

    return results


def summarize(results):
    count = len(results)

    hits = sum(
        1 for result in results
        if result["hit"]
    )

    mrr = (
        sum(
            result["reciprocal_rank"]
            for result in results
        )
        / count
        if count
        else 0.0
    )

    by_category = {}

    for result in results:
        category = result["category"]

        row = by_category.setdefault(
            category,
            {
                "count": 0,
                "hits": 0,
                "rr_sum": 0.0,
            },
        )

        row["count"] += 1

        if result["hit"]:
            row["hits"] += 1

        row["rr_sum"] += (
            result["reciprocal_rank"]
        )

    for row in by_category.values():
        row["hit_rate"] = (
            row["hits"] / row["count"]
        )
        row["mrr"] = (
            row["rr_sum"] / row["count"]
        )
        del row["rr_sum"]

    return {
        "count": count,
        "hits": hits,
        "hit_rate": (
            hits / count
            if count
            else 0.0
        ),
        "mrr": mrr,
        "by_category": by_category,
    }


def build_query_score_cache(
    questions,
    chunks,
    embeddings,
):
    bm25 = BM25Retriever(chunks)
    cache = {}

    for index, item in enumerate(
        questions,
        start=1,
    ):
        if not item["answerable"]:
            continue

        print(
            f"Embedding query "
            f"{index}/{len(questions)}: "
            f"{item['id']}"
        )

        query_embedding = embed_query(
            item["question"]
        )

        dense_scores = (
            embeddings @ query_embedding
        )

        bm25_scores = np.array(
            [
                bm25.score_document(
                    item["question"],
                    chunk_index,
                )
                for chunk_index in range(
                    len(chunks)
                )
            ],
            dtype=np.float32,
        )

        cache[item["id"]] = {
            "dense": dense_scores,
            "bm25": bm25_scores,
            "dense_normalized":
                min_max_normalize(
                    dense_scores
                ),
            "bm25_normalized":
                min_max_normalize(
                    bm25_scores
                ),
        }

    return cache


def print_comparison(configurations):
    print()
    print("=" * 62)
    print("RETRIEVAL COMPARISON")
    print("=" * 62)
    print(
        f"{'alpha':>7} "
        f"{'dense':>8} "
        f"{'BM25':>8} "
        f"{'Hit@4':>10} "
        f"{'MRR@4':>10}"
    )
    print("-" * 62)

    for config in configurations:
        alpha = config["alpha"]
        summary = config["summary"]

        print(
            f"{alpha:>7.2f} "
            f"{alpha:>7.0%} "
            f"{1.0-alpha:>7.0%} "
            f"{summary['hits']:>2}/"
            f"{summary['count']:<7} "
            f"{summary['mrr']:>10.3f}"
        )

    print()
    print(
        "alpha = 1.00 is dense only."
    )
    print(
        "alpha = 0.00 is BM25 only."
    )


def print_case_changes(
    configurations,
):
    dense = next(
        config
        for config in configurations
        if config["alpha"] == 1.0
    )

    dense_by_id = {
        row["id"]: row
        for row in dense["results"]
    }

    print()
    print("=" * 62)
    print("CHANGES RELATIVE TO DENSE BASELINE")
    print("=" * 62)

    any_change = False

    for config in configurations:
        if config["alpha"] in {
            1.0,
            0.0,
        }:
            continue

        changes = []

        for row in config["results"]:
            base = dense_by_id[row["id"]]

            if (
                row["first_gold_rank"]
                != base["first_gold_rank"]
            ):
                changes.append(
                    (
                        row["id"],
                        base["first_gold_rank"],
                        row["first_gold_rank"],
                    )
                )

        if not changes:
            continue

        any_change = True

        print(
            f"\nalpha={config['alpha']:.2f}"
        )

        for item_id, before, after in changes:
            print(
                f"  {item_id}: "
                f"{before} -> {after}"
            )

    if not any_change:
        print(
            "No hybrid alpha changed the "
            "first-gold ranks on this set."
        )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--set",
        choices=["dev", "test"],
        default="dev",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=TOP_K,
    )

    parser.add_argument(
        "--alphas",
        nargs="+",
        type=float,
        default=DEFAULT_ALPHAS,
    )

    args = parser.parse_args()

    if args.set == "test":
        raise ValueError(
            "Do not tune hybrid alpha on the "
            "held-out test set. Use --set dev."
        )

    for alpha in args.alphas:
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(
                "Every alpha must be "
                "between 0 and 1."
            )

    questions = load_questions(
        args.set
    )

    chunks = load_chunks()
    embeddings = np.load(
        EMBEDDINGS_FILE
    )

    if len(chunks) != len(embeddings):
        raise ValueError(
            "Chunk and embedding counts "
            "do not match."
        )

    print(
        f"Loaded {len(chunks)} chunks."
    )
    print(
        f"Evaluating {args.set} set "
        f"with top_k={args.top_k}."
    )
    print()

    cache = build_query_score_cache(
        questions,
        chunks,
        embeddings,
    )

    configurations = []

    for alpha in args.alphas:
        results = evaluate_configuration(
            questions,
            chunks,
            cache,
            alpha,
            args.top_k,
        )

        configurations.append(
            {
                "alpha": alpha,
                "dense_weight": alpha,
                "bm25_weight": 1.0 - alpha,
                "summary": summarize(
                    results
                ),
                "results": results,
            }
        )

    print_comparison(
        configurations
    )

    print_case_changes(
        configurations
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        OUTPUT_DIR
        / "retrieval_dev_comparison.json"
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            {
                "split": args.set,
                "top_k": args.top_k,
                "configurations":
                    configurations,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    print()
    print(
        f"Saved: {output_path}"
    )


if __name__ == "__main__":
    main()
