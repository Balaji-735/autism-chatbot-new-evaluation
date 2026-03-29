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
old_loop = """    vector_ranks: List[Optional[int]] = []
    graph_ranks: List[Optional[int]] = []
    vector_latencies: List[float] = []
    graph_latencies: List[float] = []

    for item in test_set:"""
new_loop = """    vector_ranks: List[Optional[int]] = []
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
p.write_text(t, encoding="utf-8")
print("step1")
