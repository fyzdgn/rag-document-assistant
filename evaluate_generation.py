
import json
from pathlib import Path
from statistics import mean
from collections import Counter

from src.embeddings import EmbeddingModel
from src.vector_store import VectorStore
from src.reranking import Reranker
from src.llm import LocalLLM

from src.generation_evaluation import (
    validate_citations,
    check_answer_correctness,
    calculate_groundedness,
    detect_abstention,
    evaluate_abstention
)


with open(
    "data/evaluation/generation_questions.json",
    encoding="utf-8"
) as file:
    dataset = json.load(file)


embedding_model = EmbeddingModel()
store = VectorStore()
reranker = Reranker()
llm = LocalLLM()

if store.count() == 0:
    raise RuntimeError("Index documents before evaluation.")

evaluation_results = []


for i, item in enumerate(dataset, start=1):

    question = item["question"]
    answerable = item["answerable"]

    print(f"\n--- Question {i}/{len(dataset)} ---")
    print(question)

    # 1. Retrieval

    query_embedding = embedding_model.encode([question])[0]

    results = store.search(
        query_embedding,
        top_k=5,
        min_score=0.2
    )

    # 2. Reranking and generation

    if results:
        reranked = reranker.rerank(
            question,
            results,
            top_k=2
        )

        answer = llm.generate(question, reranked)
        abstained = detect_abstention(answer)

        abstention_stage = (
            "generation" if abstained else None
        )

    else:
        reranked = []
        answer = "No relevant information found."
        abstained = True
        abstention_stage = "retrieval"

    # 3. Automatic evaluation

    citations = validate_citations(
        answer,
        len(reranked)
    )

    keyword_match = check_answer_correctness(
        answer,
        item["expected_answer"]
    )

    abstention_result = evaluate_abstention(
        answerable,
        abstained
    )

    # 4. Display answer and evidence

    print("\nGenerated answer:")
    print(answer)

    print("\nRetrieved sources:")

    for source_id, result in enumerate(
        reranked,
        start=1
    ):
        print(f"\nSource {source_id}")
        print(result["text"])

        # 5. Manual groundedness evaluation

    claims = []
    seen_claims = set()

    print("\nManual evaluation:")
    print("Enter each factual claim separately.")
    print("Press Enter when finished.")

    while True:
        claim = input("Claim: ").strip()

        if not claim:
            break

        normalized_claim = " ".join(
            claim.lower().split()
        )

        if normalized_claim in seen_claims:
            print("Duplicate claim detected.")
            print("This claim has already been evaluated.")
            continue

        while True:
            label = input(
                "Supported by context? (y/n): "
            ).strip().lower()

            if label in ("y", "n"):
                break

        claims.append({
            "text": claim,
            "supported": label == "y"
        })

        seen_claims.add(normalized_claim)

    groundedness = calculate_groundedness(claims)

    # 6. Store evaluation results

    evaluation_results.append({
        "question": question,
        "answerable": answerable,
        "expected_answer": item["expected_answer"],
        "generated_answer": answer,
        "retrieved_sources": reranked,
        "keyword_match": keyword_match,
        "citation_evaluation": citations,
        "claims": claims,
        "groundedness": groundedness,
        "abstained": abstained,
        "abstention_stage": abstention_stage,
        "abstention_result": abstention_result
    })


# 7. Aggregate metrics

keyword_scores = [
    result["keyword_match"]
    for result in evaluation_results
    if result["keyword_match"] is not None
]

groundedness_scores = [
    result["groundedness"]
    for result in evaluation_results
    if result["groundedness"] is not None
]

citation_scores = [
    result["citation_evaluation"]["citation_validity_rate"]
    for result in evaluation_results
    if result["citation_evaluation"]["citation_validity_rate"]
    is not None
]

abstention_counts = Counter(
    result["abstention_result"]
    for result in evaluation_results
)

answered_results = [
    result for result in evaluation_results
    if not result["abstained"]
]

missing_citations = sum(
    1 for result in answered_results
    if not result["citation_evaluation"]["citations"]
)


summary = {
    "total_questions": len(evaluation_results),
    "keyword_match_rate": (
        mean(keyword_scores) if keyword_scores else None
    ),
    "keyword_evaluated_answers": len(keyword_scores),
    "mean_groundedness": (
        mean(groundedness_scores)
        if groundedness_scores else None
    ),
    "groundedness_evaluated_answers": len(groundedness_scores),
    "mean_citation_validity": (
        mean(citation_scores) if citation_scores else None
    ),
    "citation_evaluated_answers": len(citation_scores),
    "answered_questions": len(answered_results),
    "missing_citations": missing_citations,
    "abstention_counts": dict(abstention_counts)
}


# 8. Save report

report = {
    "summary": summary,
    "results": evaluation_results
}

output_path = Path(
    "data/evaluation/generation_report.json"
)

with output_path.open("w", encoding="utf-8") as file:
    json.dump(report, file, indent=4)


print("\n--- GENERATION EVALUATION SUMMARY ---")

print(json.dumps(summary, indent=4))

print(f"\nReport saved to: {output_path}")
