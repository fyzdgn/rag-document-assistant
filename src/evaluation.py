
def precision_at_k(
    retrieved: list[int],
    relevant: list[int],
    k: int
) -> float:

    if k <= 0:
        raise ValueError("k must be positive.")

    hits = len(
        set(retrieved[:k]) & set(relevant)
    )

    return hits / k


def recall_at_k(
    retrieved: list[int],
    relevant: list[int],
    k: int
) -> float:

    if k <= 0:
        raise ValueError("k must be positive.")

    if not relevant:
        return 0.0

    hits = len(
        set(retrieved[:k]) & set(relevant)
    )

    return hits / len(set(relevant))


def hit_at_k(
    retrieved: list[int],
    relevant: list[int],
    k: int
) -> float:

    if k <= 0:
        raise ValueError("k must be positive.")

    return float(
        bool(set(retrieved[:k]) & set(relevant))
    )


def reciprocal_rank(
    retrieved: list[int],
    relevant: list[int]
) -> float:

    for rank, chunk_id in enumerate(
        retrieved, start=1
    ):
        if chunk_id in relevant:
            return 1 / rank

    return 0.0
