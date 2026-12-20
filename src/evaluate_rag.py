
import json
import re
from pathlib import Path
from time import perf_counter

import pandas as pd

from rag_assistant import ask_question


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "evaluation"

NATIONAL = "kb2026-17.pdf"
REGIONAL = "Regionale_Arbeitsmarktprognosen_2602.pdf"
BA_2025 = "monatsbericht-d-0-202512-pdf.pdf"
BA_2024 = "monatsbericht-d-0-202412-pdf.pdf"


def test_case(
    category,
    question,
    expected_values=None,
    expected_sources=None,
    expected_methods=None,
    manual_review=None,
    rejection=False,
    regression=False,
):
    return {
        "category": category,
        "question": question,
        "expected_values": expected_values or [],
        "expected_sources": expected_sources or [],
        "expected_methods": expected_methods or [],
        "manual_review": manual_review,
        "rejection": rejection,
        "regression": regression,
    }


TEST_CASES = [

    # National numerical questions

    test_case(
        "national_numeric",
        "What does the IAB forecast for unemployment in Germany in 2027?",
        ["3,020,000", "6.4%", "+22,000"],
        [NATIONAL],
        ["structured_table"],
        regression=True,
    ),

    test_case(
        "national_numeric",
        "What does the IAB forecast for unemployment in Germany in 2026?",
        ["2,998,000", "6.4%", "+50,000"],
        [NATIONAL],
        ["structured_table"],
    ),

    test_case(
        "national_numeric",
        "What was the unemployment rate in Germany in 2022?",
        ["2,418,000", "5.3%"],
        [NATIONAL],
        ["structured_table"],
    ),

    test_case(
        "national_numeric",
        "What was the unemployment rate in Germany in 2024?",
        ["2,787,000", "6.0%"],
        [NATIONAL],
        ["structured_table"],
    ),

    # Regional numerical questions

    test_case(
        "regional_numeric",
        "What does the IAB forecast for unemployment in Saxony in 2027?",
        ["157,700", "+1.9%", "145,200", "170,300"],
        [REGIONAL],
        ["structured_table"],
        regression=True,
    ),

    test_case(
        "regional_numeric",
        "How many unemployed persons are expected in Hamburg in 2026?",
        ["95,600"],
        [REGIONAL],
        ["structured_table"],
    ),

    test_case(
        "regional_numeric",
        "What is the unemployment forecast for Bavaria in 2027?",
        ["321,300", "-0.5%", "293,800", "348,800"],
        [REGIONAL],
        ["structured_table"],
    ),

    test_case(
        "regional_numeric",
        "What is the unemployment forecast for Mecklenburg-Vorpommern in 2027?",
        ["62,200", "-3.9%", "55,600", "68,800"],
        [REGIONAL],
        ["structured_table"],
    ),

    # Historical explanatory questions

    test_case(
        "historical_explanation",
        "Why did unemployment increase in Germany in 2025?",
        expected_sources=[BA_2025],
        expected_methods=["hybrid"],
        manual_review=(
            "Check economic weakness, weak labour demand, "
            "insufficient employment growth and job matching problems. "
            "Reference: BA December 2025, pages 8, 40 and 47."
        ),
        regression=True,
    ),

    test_case(
        "historical_explanation",
        "Why did unemployment increase in Germany in 2024?",
        expected_sources=[BA_2024],
        expected_methods=["hybrid"],
        manual_review=(
            "Check economic stagnation, weak vacancy demand "
            "and insufficient employment growth. "
            "Reference: BA December 2024, page 8."
        ),
    ),

    # Compound question

    test_case(
        "compound",
        "Why did unemployment increase in Germany in 2025, "
        "and what does the IAB forecast for unemployment in Bavaria in 2027?",
        ["321,300", "-0.5%"],
        [BA_2025, REGIONAL],
        ["hybrid", "structured_table"],
        manual_review=(
            "Check both sub-questions independently. "
            "Verify the historical explanation against BA December 2025 "
            "and the numerical forecast against the regional IAB table."
        ),
    ),

    # Out-of-domain questions

    test_case(
        "out_of_domain",
        "What is the population of Japan?",
        rejection=True,
        regression=True,
    ),

    test_case(
        "out_of_domain",
        "How do I bake a chocolate cake?",
        rejection=True,
    ),

    # German-language question

    test_case(
        "german_numeric",
        "Wie hoch wird die Arbeitslosenquote in Deutschland 2027 sein?",
        ["6,4 %", "3.020.000"],
        [NATIONAL],
        ["structured_table"],
    ),
]


def evaluate_case(case, test_id):
    """Run a question and evaluate its observable outputs."""

    print(
        f"\n[{test_id}/{len(TEST_CASES)}] "
        f"{case['question']}",
        flush=True,
    )

    start = perf_counter()

    try:
        answer, sources = ask_question(case["question"])
        elapsed = round(perf_counter() - start, 3)

        source_files = {
            source["metadata"]["source"]
            for source in sources
        }

        methods = {
            source.get("retrieval_method", "")
            for source in sources
        }

        cited_references = set(
            re.findall(r"\bS\d+\b", answer)
        )

        hybrid_references = {
            source["reference"]
            for source in sources
            if source.get("retrieval_method") == "hybrid"
        }

        # Check whether the hybrid answer contains an inline citation.
        hybrid_citation_present = (
            bool(hybrid_references & cited_references)
            if hybrid_references
            else None
        )

        # Automated expected-value checks.
        values_match = all(
            value in answer
            for value in case["expected_values"]
        )

        sources_match = set(
            case["expected_sources"]
        ).issubset(source_files)

        methods_match = set(
            case["expected_methods"]
        ).issubset(methods)

        if case["rejection"]:
            passed = (
                not sources
                and "could not find sufficient evidence"
                in answer.lower()
            )

        else:
            passed = (
                bool(answer.strip())
                and bool(sources)
                and values_match
                and sources_match
                and methods_match
            )

        # Explanatory answers require human verification.
        if not passed:
            status = "FAIL"

        elif case["manual_review"]:
            status = "REVIEW"

        else:
            status = "PASS"

        error = ""

    except Exception as exc:

        elapsed = round(perf_counter() - start, 3)

        answer = ""
        sources = []
        source_files = set()
        methods = set()
        hybrid_citation_present = None

        values_match = False
        sources_match = False
        methods_match = False
        passed = False

        status = "ERROR"
        error = str(exc)

    print(
        f"Result: {status} | "
        f"Response time: {elapsed:.3f} seconds",
        flush=True,
    )

    return {
        "test_id": test_id,
        "category": case["category"],
        "test_type": (
            "regression" if case["regression"] else "additional"
        ),
        "question": case["question"],
        "expected_values": " | ".join(case["expected_values"]),
        "expected_sources": " | ".join(case["expected_sources"]),
        "actual_answer": answer,
        "retrieved_sources": " | ".join(sorted(source_files)),
        "retrieval_methods": " | ".join(sorted(methods)),
        "expected_values_match": values_match,
        "expected_sources_match": sources_match,
        "expected_methods_match": methods_match,
        "hybrid_citation_present": hybrid_citation_present,
        "automated_checks_passed": passed,
        "status": status,
        "response_time_seconds": elapsed,
        "manual_review_guidance": case["manual_review"] or "",
        "manual_review_result": "",
        "error": error,
    }


def main():

    OUTPUT.mkdir(parents=True, exist_ok=True)

    print("German Labour Market RAG — Evaluation")
    print(f"Total questions: {len(TEST_CASES)}")

    results = [
        evaluate_case(case, test_id)
        for test_id, case in enumerate(TEST_CASES, start=1)
    ]

    df = pd.DataFrame(results)

    csv_path = OUTPUT / "rag_evaluation_results.csv"
    summary_path = OUTPUT / "rag_evaluation_summary.json"

    df.to_csv(
        csv_path,
        index=False,
        encoding="utf-8-sig",
    )

    numeric = df[
        df["category"].isin([
            "national_numeric",
            "regional_numeric",
            "german_numeric",
        ])
    ]

    rejection = df[
        df["category"] == "out_of_domain"
    ]

    summary = {
        "total_questions": len(df),
        "passed": int((df["status"] == "PASS").sum()),
        "manual_review_required": int(
            (df["status"] == "REVIEW").sum()
        ),
        "failed": int((df["status"] == "FAIL").sum()),
        "errors": int((df["status"] == "ERROR").sum()),
        "numerical_tests": len(numeric),
        "numerical_tests_passed": int(
            numeric["automated_checks_passed"].sum()
        ),
        "out_of_domain_tests": len(rejection),
        "out_of_domain_tests_passed": int(
            rejection["automated_checks_passed"].sum()
        ),
        "mean_response_time_seconds": round(
            float(df["response_time_seconds"].mean()), 3
        ),
        "median_response_time_seconds": round(
            float(df["response_time_seconds"].median()), 3
        ),
        "total_response_time_seconds": round(
            float(df["response_time_seconds"].sum()), 3
        ),
    }

    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\n" + "=" * 50)
    print("EVALUATION SUMMARY")
    print("=" * 50)

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nGenerated files:")
    print(csv_path)
    print(summary_path)


if __name__ == "__main__":
    main()
