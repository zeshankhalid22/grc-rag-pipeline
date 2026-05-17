from typing import Any, Dict, List

def hybrid_rerank(query: str, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    query_terms = set(query.lower().split())

    def score(item: Dict) -> float:
        text = item["text"].lower()
        keyword_hits = sum(1 for t in query_terms if t in text)
        return item["score"] + (0.1 * keyword_hits)

    return sorted(results, key=score, reverse=True)
