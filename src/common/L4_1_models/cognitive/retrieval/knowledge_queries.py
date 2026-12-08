def weighted_aggregate(queries, weights=None):
    if not queries:
        return {}
    if weights is None:
        weights = [1.0 / len(queries)] * len(queries)
    total_weight = sum(weights)
    if total_weight == 0:
        weights = [1.0] * len(queries)
        total_weight = len(queries)
    normalized = [w / total_weight for w in weights]
    result = {}
    for q, w in zip(queries, normalized):
        for k, v in q.items():
            result[k] = result.get(k, 0.0) + v * w
    return result
