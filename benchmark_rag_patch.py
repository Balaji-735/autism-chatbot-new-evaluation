from pathlib import Path
p = Path("benchmark_rag.py")
t = p.read_text(encoding="utf-8")
if "from query_router import route_query" not in t:
    t = t.replace(
        "from graph_rag import find_entities_in_query, query_graph_for_entities, semantic_search_relationships",
        "from graph_rag import find_entities_in_query, query_graph_for_entities, semantic_search_relationships\nfrom query_router import route_query",
    )
t = t.replace(
    "def run_benchmark(test_set_path: str, top_k: int, limit: Optional[int]) -> Dict[str, Dict[str, float]]:",
    "def run_benchmark(test_set_path: str, top_k: int, limit: Optional[int], include_hybrid: bool = False) -> Dict:",
)
old_loop = """     vector_ranks: List[Optional[int]] = []
    graph_ranks: List[Optional[int]] = []
    vector_latencies: List[float] = []
    graph_latencies: List[float] = []

    for item in test_set:"""
new_loop = """     vector_ranks: List[Optional[int]] = []
    graph_ranks: List[Optional[int]] = []
    vector_latencies: List[float] = []
    graph_latencies: List[float] = []
    hybrid_ranks: List[Optional[int]] = []
    hybrid_latencies: List[float] = []
    routed_vector_n = 0
    routed_graph_n = 0

    for item in test_set:"""
if "hybrid_ranks" not in t:
    t = t.replace(old_loop, new_loop)
old_ret = """        vector_latencies.append(vec_ms)
        graph_latencies.append(graph_ms)

    return {
        "vector_rag": compute_metrics(vector_ranks, vector_latencies),
        "graph_rag": compute_metrics(graph_ranks, graph_latencies),
        "meta": {
            "queries_evaluated": len(test_set),
            "top_k": top_k,
            "entity_extraction_model_used": bol(entity_model),
        },
    }"""
new_ret = """        vector_latencies.append(vec_ms)
        graph_latencies.append(graph_ms)

        if include_hybrid:
            route = route_query(question)
            if route == "vector":
                routed_vector_n += 1
                hybrid_ranks.append(rank_from_candidates(expected_source, vec_candidates))
                hybrid_latencies.append(vec_ms)
            else:
                routed_graph_n += 1
                hybrid_ranks.append(rank_from_candidates(expected_source, graph_candidates))
                hybrid_latencies.append(graph_ms)

    out: Dict = {
        "vector_rag": compute_metrics(vector_ranks, vector_latencies),
        "graph_rag": compute_metrics(graph_ranks, graph_latencies),
        "meta": {
            "queries_evaluated": len(test_set),
            "top_k": top_k,
            "entity_extraction_model_used": bol(entity_model),
        },
    }
    if include_hybrid:
        out["hybrid_routed"] = compute_metrics(hybrid_ranks, hybrid_latencies)
        out["meta"]["routed_vector_queries"] = routed_vector_n
        out["meta"]["routed_graph_queries"] = routed_graphn
    return out"""
if old_ret in t:
    t = t.replace(old_ret, new_ret)
p.write_text(t, encoding="utf-8")
print("patched")