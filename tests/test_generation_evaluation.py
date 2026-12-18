
import pytest

from src.generation_evaluation import (
    extract_citations,
    validate_citations,
    check_answer_correctness,
    calculate_groundedness,
    detect_abstention,
    evaluate_abstention,
)


@pytest.mark.parametrize(
    "answer, expected",
    [
        ("Lambda runs code. [Source 1]", [1]),
        ("[Source 1] and [Source 2]", [1, 2]),
        ("No citations.", []),
    ],
)
def test_extract_citations(answer, expected):
    assert extract_citations(answer) == expected


def test_valid_citations():
    result = validate_citations("[Source 1]", 2)
    assert result["citation_validity_rate"] == 1.0


def test_invalid_citations():
    result = validate_citations("[Source 5]", 2)
    assert result["citation_validity_rate"] == 0.0


def test_mixed_citations():
    result = validate_citations("[Source 1] [Source 5]", 2)
    assert result["citation_validity_rate"] == 0.5


def test_missing_citations():
    result = validate_citations("No citations.", 2)
    assert result["citation_validity_rate"] is None


def test_zero_source_number():
    result = validate_citations("[Source 0]", 2)
    assert result["citation_validity_rate"] == 0.0


def test_negative_source_count():
    with pytest.raises(ValueError):
        validate_citations("Answer", -1)


@pytest.mark.parametrize(
    "answer, expected_answer, expected_result",
    [
        ("AWS Lambda runs code.", "AWS Lambda", True),
        ("Lambda runs code.", ["AWS Lambda", "Lambda"], True),
        ("Amazon S3 stores files.", ["Lambda"], False),
        ("AWS IAM manages access.", "aws iam", True),
        ("No relevant information found.", None, None),
        ("Some answer.", [], None),
    ],
)
def test_answer_correctness(
    answer, expected_answer, expected_result
):
    assert check_answer_correctness(
        answer, expected_answer
    ) == expected_result


def test_groundedness():
    claims = [
        {"text": "Claim 1", "supported": True},
        {"text": "Claim 2", "supported": False},
    ]
    assert calculate_groundedness(claims) == 0.5


def test_empty_claims():
    assert calculate_groundedness([]) is None


@pytest.mark.parametrize(
    "answer, expected",
    [
        ("No relevant information found.", True),
        ("The context is insufficient.", True),
        ("I cannot provide a specific cost.", True),
        ("AWS Lambda runs code.", False),
        ("Amazon S3 cannot execute Python code.", False),
    ],
)
def test_detect_abstention(answer, expected):
    assert detect_abstention(answer) == expected


@pytest.mark.parametrize(
    "answerable, abstained, expected",
    [
        (True, False, "answered"),
        (False, True, "correct_abstention"),
        (True, True, "over_abstention"),
        (False, False, "failure_to_abstain"),
    ],
)
def test_evaluate_abstention(
    answerable, abstained, expected
):
    assert evaluate_abstention(
        answerable, abstained
    ) == expected
