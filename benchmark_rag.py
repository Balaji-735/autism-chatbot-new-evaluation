import argparse
import json
import os
import re
import statistics
import time
from typing import Dict, List, Optional, Tuple

from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI

from get_embedding_function import get_embedding_function
from get_graph_db import get_graph_db
from graph_rag import find_entities_in_query, query_graph_for_entities, semantic_search_relationships


CHROMA_PATH = "chroma"
TEST_SET_PATH = "evaluation/data/autism_qa_test_set.json"


def normalize_text(value: str) -> str:
    if not value:
        return ""
    value = os.path.basename(value)
    value = re.sub(r"\.[A-Za-z0-9]+$", "", value)
    value = value.lower()
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def source_aliases(source: str) -> List[str]:
    norm = normalize_text(source)
    aliases = {norm}
    compressed = norm.replace(" ", "")
    if compressed:
        aliases.add(compressed)

    manual = {
        "dsm 5": {"dsm5", "dsm 5"},
        "who": {"who", "world health organization"},
        "cdc": {"cdc", "centers for disease control"},
        "apa": {"apa", "american psychiatric association"},
        "ados manual": {"ados", "ados manual", "autism diagnostic observation schedule"},
    }
    for key, vals in manual.items():
        if key in norm:
            aliases |= vals
    return sorted(a for a in aliases if a)


def is_relevant(expected_source: str, candidate_text: str) -> bool:
    expected = source_aliases(expected_source)
    cand_norm = normalize_text(candidate_text)
    cand_comp = cand_norm.replace(" ", "")

    for alias in expected:
        if len(alias) <= 4:
            if re.search(rf"\b{re.escape(alias)}\b", cand_norm):
                return True
        if alias in cand_norm or alias in cand_comp:
            return True
    return False


def extract_keywords(query_text: str) -> List[str]:
    important_terms = [
        "autism", "autistic", "asc", "asd", "prevalence", "statistics", "number",
        "people", "boys", "girls", "gender", "sex", "difference", "different",
        "affect", "symptoms", "diagnosis", "diagnose", "diagnosed", "treatment",
        "research", "study", "epidemiology", "rate", "percentage", "severity",
        "intervention", "therapy", "behavior", "social", "communication", "cure",
        "curable", "treat", "prevent", "manage", "support", "help", "improve",
        "age", "ages", "month", "months", "year", "years", "old", "older",
        "younger", "early", "late", "two", "three", "four", "five", "six",
        "18", "24", "36", "before", "after", "by age",
    ]
    query_lower = query_text.lower()
    keywords = [t for t in important_terms if t in query_lower]
    words = re.findall(r"\b\w+\b", query_lower)
    keywords.extend(w for w in words if len(w) > 2)
    return sorted(set(keywords))


def rank_from_candidates(expected_source: str, candidates: List[str]) -> Optional[int]:
    for idx, cand in enumerate(candidates, start=1):
        if is_relevant(expected_source, cand):
            return idx
    return None


def compute_metrics(ranks: List[Optional[int]], latencies_ms: List[float]) -> Dict[str, float]:
    mrr5_vals = [(1.0 / r) if (r is not None and r <= 5) else 0.0 for r in ranks]
    rec10_vals = [1.0 if (r is not None and r <= 10) else 0.0 for r in ranks]
    return {
        "MRR@5": sum(mrr5_vals) / len(mrr5_vals) if mrr5_vals else 0.0,
        "Recall@10": sum(rec10_vals) / len(rec10_vals) if rec10_vals else 0.0,
        "Median Latency (ms)": statistics.median(latencies_ms) if latencies_ms else 0.0,
        "p95 Latency (ms)": (
            statistics.quantiles(latencies_ms, n=100)[94] if len(latencies_ms) >= 20
            else max(latencies_ms) if latencies_ms
            else 0.0
        ),
    }


def vector_retrieve_candidates(query: str, db: Chroma, top_k: int) -> Tuple[List[str], float]:
    t0 = time.perf_counter()
    results = db.similarity_search_with_score(query, k=top_k)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    candidates = []
    for doc, _score in results:
        src = str(doc.metadata.get("source", ""))
        content = doc.page_content or ""
        candidates.append(f"{src} || {content[:500]}")
    return candidates, elapsed_ms


def graph_retrieve_candidates(
    query: str,
    driver,
    embedding_function,
    top_k: int,
    entity_model: Optional[ChatOpenAI],
) -> Tuple[List[str], float]:
    t0 = time.perf_counter()
    keywords = extract_keywords(query)

    entities: List[str] = []
    if entity_model is not None:
        try:
            entities = find_entities_in_query(query, entity_model)
        except Exception:
            entities = []

    graph_results = query_graph_for_entities(
        driver,
        entities,
        max_hops=2,
        query_keywords=keywords[:10],
    )

    # Add semantic relationship retrieval for better recall.
    try:
        query_embedding = embedding_function.embed_query(query)
        semantic_rels = semantic_search_relationships(
            driver,
            query,
            query_embedding,
            limit=max(30, top_k * 3),
        )
    except Exception:
        semantic_rels = []

    rels = list(graph_results.get("relationships", []))
    seen = {
        (
            rel.get("source"),
            rel.get("target"),
            rel.get("relationship_type"),
            rel.get("source_doc"),
            rel.get("page"),
        )
        for rel in rels
    }
    for rel in semantic_rels:
        key = (
            rel.get("source"),
            rel.get("target"),
            rel.get("relationship_type"),
            rel.get("source_doc"),
            rel.get("page"),
        )
        if key not in seen:
            rels.append(rel)
            seen.add(key)

    source_scores: Dict[str, float] = {}
    source_contexts: Dict[str, List[str]] = {}

    for ent in graph_results.get("entities", []):
        src = str(ent.get("source_doc", "")).strip()
        if not src:
            continue
        source_scores[src] = max(source_scores.get(src, 0.0), 1.0)

    for rel in rels:
        src = str(rel.get("source_doc", "")).strip()
        if not src:
            continue
        context = str(rel.get("context", ""))
        count = float(rel.get("count", 0) or 0)
        conf = str(rel.get("confidence", ""))
        sem = rel.get("semantic_score")
        sem_boost = (1.0 - float(sem)) * 50.0 if sem is not None else 0.0
        conf_boost = 5.0 if conf == "HIGH" else 2.0 if conf == "MEDIUM" else 0.0
        score = sem_boost + conf_boost + (2.0 * count) + min(len(context) / 80.0, 10.0)
        source_scores[src] = max(source_scores.get(src, 0.0), score)
        if context:
            source_contexts.setdefault(src, []).append(context[:500])

    ranked_sources = sorted(source_scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
    candidates = [
        f"{src} || {' '.join(source_contexts.get(src, [])[:2])}"
        for src, _ in ranked_sources
    ]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return candidates, elapsed_ms


def maybe_build_entity_model() -> Optional[ChatOpenAI]:
    api_key = os.getenv("CEREBRAS_API_KEY")
    if not api_key or api_key == "your-cerebras-api-key-here":
        return None
    api_base = os.getenv("CEREBRAS_API_BASE", "https://api.cerebras.ai/v1")
    model_name = os.getenv("BASE_MODEL_NAME", "llama-3.3-70b")
    return ChatOpenAI(
        model=model_name,
        temperature=0.0,
        api_key=api_key,
        base_url=api_base,
        max_tokens=512,
    )


def run_benchmark(test_set_path: str, top_k: int, limit: Optional[int]) -> Dict:
    with open(test_set_path, "r", encoding="utf-8") as f:
        test_set = json.load(f)

    if limit is not None:
        test_set = test_set[:limit]

    embedding_function = get_embedding_function()
    vector_db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embedding_function)
    graph_driver = get_graph_db()
    if graph_driver is None:
        raise RuntimeError("Neo4j connection is unavailable; cannot evaluate Graph RAG.")
    entity_model = maybe_build_entity_model()

    vector_ranks: List[Optional[int]] = []
    graph_ranks: List[Optional[int]] = []
    vector_latencies: List[float] = []
    graph_latencies: List[float] = []

    for item in test_set:
        question = item["question"]
        expected_source = item["source"]

        vec_candidates, vec_ms = vector_retrieve_candidates(question, vector_db, top_k=top_k)
        graph_candidates, graph_ms = graph_retrieve_candidates(
            question,
            graph_driver,
            embedding_function,
            top_k=top_k,
            entity_model=entity_model,
        )

        vector_ranks.append(rank_from_candidates(expected_source, vec_candidates))
        graph_ranks.append(rank_from_candidates(expected_source, graph_candidates))
        vector_latencies.append(vec_ms)
        graph_latencies.append(graph_ms)

    return {
        "vector_rag": compute_metrics(vector_ranks, vector_latencies),
        "graph_rag": compute_metrics(graph_ranks, graph_latencies),
        "meta": {
            "queries_evaluated": len(test_set),
            "top_k": top_k,
            "entity_extraction_model_used": bool(entity_model),
        },
    }


def print_table(results: Dict) -> None:
    vec = results["vector_rag"]
    graph = results["graph_rag"]
    print("\nRetrieval Benchmark (higher is better for MRR/Recall; lower is better for latency)\n")
    print(f"{'Metric':<24} {'Vector RAG':>14} {'Graph RAG':>14}")
    print("-" * 54)
    for metric in ["MRR@5", "Recall@10", "Median Latency (ms)", "p95 Latency (ms)"]:
        print(f"{metric:<24} {vec[metric]:>14.4f} {graph[metric]:>14.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Vector RAG vs Graph RAG retrieval metrics.")
    parser.add_argument("--test-set", default=TEST_SET_PATH, help="Path to autism QA JSON test set.")
    parser.add_argument("--top-k", type=int, default=10, help="Top-k retrieval depth (must be >= 10 for Recall@10).")
    parser.add_argument("--limit", type=int, default=None, help="Optional number of test queries to evaluate.")
    parser.add_argument("--save-json", default=None, help="Optional path to save JSON results.")
    args = parser.parse_args()

    if args.top_k < 10:
        raise ValueError("--top-k must be at least 10 to compute Recall@10.")

    results = run_benchmark(args.test_set, args.top_k, args.limit)
    print_table(results)
    print("\nMeta:", json.dumps(results["meta"], indent=2))

    if args.save_json:
        with open(args.save_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved results to: {args.save_json}")


if __name__ == "__main__":
    main()
