import re


def extract_citations(answer: str) -> list[int]:
    """Extract source IDs from a generated answer."""

    pattern = r"\[Source (\d+)\]"

    matches = re.findall(pattern, answer)

    return [int(match) for match in matches]

def validate_citations(
    answer: str,
    source_count: int
) -> dict:
    """Validate citations against available sources."""

    if source_count < 0:
        raise ValueError("Source count cannot be negative.")

    citations = extract_citations(answer)

    valid_citations = [
        citation for citation in citations
        if 1 <= citation <= source_count
    ]

    invalid_citations = [
        citation for citation in citations
        if not 1 <= citation <= source_count
    ]

    citation_validity_rate = (
        len(valid_citations) / len(citations)
        if citations else None
    )

    return {
        "citations": citations,
        "valid_citations": valid_citations,
        "invalid_citations": invalid_citations,
        "citation_validity_rate": citation_validity_rate
    }


def check_answer_correctness(
    answer: str,
    expected_answer: str | list[str] | None
) -> bool | None:
    """Check whether an accepted answer appears in the response."""

    if expected_answer is None:
        return None

    if isinstance(expected_answer, str):
        expected_answer = [expected_answer]

    normalized_answer = answer.lower().strip()

    accepted_answers = [
        alias.lower().strip()
        for alias in expected_answer
        if alias.strip()
    ]

    if not accepted_answers:
        return None

    return any(
        alias in normalized_answer
        for alias in accepted_answers
    )

def calculate_groundedness(
    claims: list[dict]
) -> float | None:
    """Calculate the proportion of supported claims."""

    if not claims:
        return None

    supported_claims = sum(
        1 for claim in claims
        if claim["supported"]
    )

    return supported_claims / len(claims)

def detect_abstention(answer: str) -> bool:
    """Detect common abstention phrases."""

    abstention_phrases = [
        "no relevant information",
        "insufficient information",
        "not enough information",
        "cannot determine",
        "unable to determine",
        "context is insufficient",
        "not provided in the context",
        "does not provide information",
        "do not have enough information",
        "cannot provide a specific",
        "cannot answer the question",
        "unable to answer",
        "not mentioned in the context",
        "not specified in the context",
        "context does not contain",
        "cannot be determined"
    ]

    normalized_answer = " ".join(
        answer.lower().split()
    )

    return any(
        phrase in normalized_answer
        for phrase in abstention_phrases
    )
def evaluate_abstention(
    answerable: bool,
    abstained: bool
) -> str:
    """Classify the system's abstention behavior."""

    if answerable and not abstained:
        return "answered"

    if not answerable and abstained:
        return "correct_abstention"

    if answerable and abstained:
        return "over_abstention"

    return "failure_to_abstain"