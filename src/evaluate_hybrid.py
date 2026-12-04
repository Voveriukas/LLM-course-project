import sys

import evaluate
from hybrid_rag import answer_question


SYSTEM_NAME = "hybrid_dense_bm25_a08"


def main():
    evaluate.answer_question = answer_question

    if "--name" not in sys.argv:
        sys.argv.extend(
            [
                "--name",
                SYSTEM_NAME,
            ]
        )

    evaluate.main()


if __name__ == "__main__":
    main()
