"""
LLM-as-judge evaluation for Vector RAG vs Graph RAG.

Reports mean scores in [0, 1] for:
  - Faithfulness: answer grounded in retrieved context
  - Factual correctness: alignment with labeled correct option (MCQ ground truth)
  - Context relevance: retrieved context useful for the question
  - Answer relevance: answer addresses the question

Requires: Chroma DB, Neo4j (for graph), CEREBRAS_API_KEY / model from .env (same as api_server).

Note: Graph path uses hybrid (top-3 vector + graph). Context for the graph judge matches that layout.
Graph context is rebuilt separately for judging (second pass per question). Use --limit for faster runs.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from typing import Any, Dict, List, Optional

from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate

from api_server import get_db, get_model, query_rag
from get_embedding_function import get_embedding_function
from get_graph_db import get_graph_db
from graph_rag import (
    build_graph_context,
    build_hybrid_context_display,
    find_entities_in_query,
    query_graph_for_entities,
    query_graph_rag,
    semantic_search_relationships,
)

DEFAULT_TEST_SET = "evaluation/data/autism_qa_test_set.json"

_IMPORTANT_TERMS = [
    "autism", "autistic", "asc", "asd", "prevalence", "statistics", "number", "people",
    "boys", "girls", "gender", "sex", "difference", "different", "affect", "symptoms",
    "diagnosis", "diagnose", "diagnosed", "treatment", "research", "study", "epidemiology",
    "rate", "percentage", "severity", "intervention", "therapy", "behavior", "social",
    "communication", "cure", "curable", "treat", "prevent", "manage", "support", "help",
    "improve", "age", "ages", "month", "months", "year", "years", "old", "older", "younger",
    "early", "late", "two", "three", "four", "five", "six", "18", "24", "36", "before",
    "after", "by age",
]


def _query_keywords(query_text: str) -> List[str]:
    query_lower = query_text.lower()
    keywords = [t for t in _IMPORTANT_TERMS if t in query_lower]
    keywords.extend(w for w in re.findall(r"\b\w+\b", query_lower) if len(w) > 2)
    return list(dict.fromkeys(keywords))


def vector_retrieved_context(db: Chroma, question: str, k: int = 5) -> str:
    rows = db.similarity_search_with_score(question, k=k)
    if not rows:
        return ""
    return "\n\n---\n\n".join(doc.page_content or "" for doc, _ in rows)


def graph_retrieved_context(question: str, model, driver) -> str:
    """Mirror graph_rag.query_graph_rag context construction (through build_graph_context)."""
    query_entities = find_entities_in_query(question, model)
    keywords = _query_keywords(question)
    graph_results = query_graph_for_entities(
        driver, query_entities, max_hops=2, query_keywords=keywords[:10]
    )
    try:
        embedding_func = get_embedding_function()
        query_embedding = embedding_func.embed_query(question)
        semantic_relationships = semantic_search_relationships(
            driver, question, query_embedding, limit=20
        )
        existing_rel_keys = {
            (r.get("source"), r.get("target"), r.get("relationship_type"), r.get("source_doc"), r.get("page"))
            for r in graph_results["relationships"]
        }
        for sem_rel in semantic_relationships:
            key = (
                sem_rel.get("source"),
                sem_rel.get("target"),
                sem_rel.get("relationship_type"),
                sem_rel.get("source_doc"),
                sem_rel.get("page"),
            )
            if key not in existing_rel_keys:
                sem_rel["found_by"] = "semantic_search"
                graph_results["relationships"].append(sem_rel)
                existing_rel_keys.add(key)
        graph_results["relationships"].sort(
            key=lambda x: (x.get("semantic_score", 1.0), -x.get("count", 0))
        )
    except Exception:
        pass
    return build_graph_context(graph_results, query_keywords=keywords)


_JUDGE_TEMPLATE = ChatPromptTemplate.from_template(
    """You are an expert evaluator for retrieval-augmented QA.

Question:
{question}

Ground-truth correct answer (from labeled multiple-choice key; use this only for factual_correctness):
{ground_truth}

Retrieved context (may be empty):
---
{context}
---

Model answer:
{answer}

Score each metric from 0.0 to 1.0 (use two decimal places):
1) faithfulness: Is every substantive claim in the model answer supported by or entailed by the retrieved context? 1.0 = fully grounded; 0.0 = contradictions or invented facts relative to context. If context is empty and the answer asserts specific facts, score low.
2) factual_correctness: Does the model answer match or clearly entail the ground-truth answer? Ignore letter prefixes; judge semantic meaning. 1.0 = clearly correct; 0.0 = wrong or contradicts ground truth.
3) context_relevance: Is the retrieved context substantively relevant to answering the question? 1.0 = on-topic and useful; 0.0 = irrelevant or empty when substance was needed.
4) answer_relevance: Does the model answer directly address what the question asks? 1.0 = focused and complete enough; 0.0 = off-topic or evasive.

Respond with ONLY a single JSON object and no other text, in this exact shape:
{{"faithfulness": <float>, "factual_correctness": <float>, "context_relevance": <float>, "answer_relevance": <float>}}
"""
)


def _parse_score_json(text: str) -> Dict[str, float]:
    text = (text or "").strip()
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError(f"No JSON object in judge output: {text[:300]!r}")
    obj = json.loads(text[start : end + 1])
    out = {}
    for key in ("faithfulness", "factual_correctness", "context_relevance", "answer_relevance"):
        v = obj.get(key)
        if v is None:
            raise ValueError(f"Missing key {key} in {obj}")
        out[key] = float(v)
    return out


def judge_scores(
    judge_model,
    question: str,
    ground_truth: str,
    context: str,
    answer: str,
) -> Dict[str, float]:
    prompt = _JUDGE_TEMPLATE.format(
        question=question,
        ground_truth=ground_truth,
        context=context or "(empty)",
        answer=answer or "(empty)",
    )
    resp = judge_model.invoke([("human", prompt)])
    raw = resp.content if hasattr(resp, "content") else str(resp)
    return _parse_score_json(raw)


def ground_truth_answer(item: Dict[str, Any]) -> str:
    opts = item.get("options") or {}
    key = item.get("correct_answer")
    if key is None or key not in opts:
        return ""
    return str(opts[key])


def mean_metrics(rows: List[Dict[str, float]]) -> Dict[str, float]:
    if not rows:
        return {
            "faithfulness": 0.0,
            "factual_correctness": 0.0,
            "context_relevance": 0.0,
            "answer_relevance": 0.0,
        }
    keys = ("faithfulness", "factual_correctness", "context_relevance", "answer_relevance")
    return {k: statistics.mean(r[k] for r in rows) for k in keys}


def run_evaluation(
    test_set_path: str,
    limit: Optional[int],
    k_vector: int,
) -> Dict[str, Any]:
    with open(test_set_path, "r", encoding="utf-8") as f:
        items: List[Dict[str, Any]] = json.load(f)
    if limit is not None:
        items = items[:limit]

    gen_model = get_model()
    judge_model = get_model()
    db = get_db()
    driver = get_graph_db()
    if driver is None:
        raise RuntimeError("Neo4j is unavailable; cannot evaluate Graph RAG.")

    graph_scores: List[Dict[str, float]] = []
    vector_scores: List[Dict[str, float]] = []
    per_item: List[Dict[str, Any]] = []

    for item in items:
        q = item["question"]
        ref = ground_truth_answer(item)

        v_ctx = vector_retrieved_context(db, q, k=k_vector)
        g_ctx = build_hybrid_context_display(
            vector_retrieved_context(db, q, k=3),
            graph_retrieved_context(q, gen_model, driver),
        )

        v_answer, _v_src = query_rag(q, db, gen_model)
        g_answer, _g_src = query_graph_rag(q, gen_model, driver, vector_db=db, vector_top_k=3)

        try:
            vs = judge_scores(judge_model, q, ref, v_ctx, v_answer)
        except Exception as e:
            vs = {"faithfulness": 0.0, "factual_correctness": 0.0, "context_relevance": 0.0, "answer_relevance": 0.0, "_error": str(e)}
        try:
            gs = judge_scores(judge_model, q, ref, g_ctx, g_answer)
        except Exception as e:
            gs = {"faithfulness": 0.0, "factual_correctness": 0.0, "context_relevance": 0.0, "answer_relevance": 0.0, "_error": str(e)}

        vector_scores.append({k: vs[k] for k in ("faithfulness", "factual_correctness", "context_relevance", "answer_relevance")})
        graph_scores.append({k: gs[k] for k in ("faithfulness", "factual_correctness", "context_relevance", "answer_relevance")})

        per_item.append(
            {
                "id": item.get("id"),
                "question": q,
                "ground_truth": ref,
                "vector": {"answer": v_answer, "scores": vs},
                "graph": {"answer": g_answer, "scores": gs},
            }
        )

    return {
        "vector_rag": mean_metrics(vector_scores),
        "graph_rag": mean_metrics(graph_scores),
        "meta": {
            "test_set": test_set_path,
            "queries_evaluated": len(items),
            "vector_top_k": k_vector,
        },
        "per_item": per_item,
    }


def print_table(results: Dict[str, Any]) -> None:
    v = results["vector_rag"]
    g = results["graph_rag"]
    print("\nRAG quality (LLM judge, means in [0,1]; higher is better)\n")
    print(f"{'Metric':<22} {'Graph':>12} {'Vector':>12}")
    print("-" * 48)
    for key, label in (
        ("faithfulness", "Faithfulness"),
        ("factual_correctness", "Factual Correctness"),
        ("context_relevance", "Context Relevance"),
        ("answer_relevance", "Answer Relevance"),
    ):
        print(f"{label:<22} {g[key]:>12.2f} {v[key]:>12.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Graph vs Vector RAG with LLM judge metrics.")
    parser.add_argument("--test-set", default=DEFAULT_TEST_SET, help="Path to autism QA JSON.")
    parser.add_argument("--limit", type=int, default=None, help="Max number of questions.")
    parser.add_argument("--vector-k", type=int, default=5, help="Vector RAG top-k chunks (match api_server).")
    parser.add_argument("--save-json", default=None, help="Optional path to save full results JSON.")
    args = parser.parse_args()

    results = run_evaluation(args.test_set, args.limit, args.vector_k)
    print_table(results)
    print("\nMeta:", json.dumps(results["meta"], indent=2))

    if args.save_json:
        # per_item can be large; allow saving without per_item via flag in future if needed
        with open(args.save_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved results to: {args.save_json}")


if __name__ == "__main__":
    main()
