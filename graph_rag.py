"""
Graph RAG query system using Neo4j knowledge graph.
"""
import re
from typing import Any, List, Dict, Tuple, Optional
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from get_graph_db import graph_session, get_graph_db
from entity_extraction import extract_entities_hybrid
from get_embedding_function import get_embedding_function
from urllib.parse import quote
import os
import numpy as np
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

BASE_MODEL_NAME = os.getenv("BASE_MODEL_NAME", "llama-3.3-70b")
DATA_PATH = "data"


def find_entities_in_query(query: str, model: ChatOpenAI) -> List[str]:
    """Extract entity names from the query that might exist in the graph."""
    entities = extract_entities_hybrid(query, model)
    return [e["name"] for e in entities]


def _semantic_scan_batch_size() -> int:
    raw = os.getenv("GRAPH_SEMANTIC_SCAN_BATCH", "80")
    try:
        return max(25, min(200, int(raw)))
    except ValueError:
        return 80


def _semantic_scan_max_rels() -> int:
    raw = os.getenv("GRAPH_SEMANTIC_SCAN_MAX", "400")
    try:
        return max(50, min(2000, int(raw)))
    except ValueError:
        return 400


def semantic_search_relationships(driver, query_text: str, query_embedding: List[float], limit: int = 30) -> List[Dict]:
    """
    Perform semantic search on relationship contexts using embeddings.
    This allows Graph RAG to find relevant relationships even without exact entity matches.

    Over Neo4j HTTP Query API, fetching many wide rows in one call often causes IncompleteRead /
    timeouts. Relationships are scanned in smaller SKIP/LIMIT batches (see GRAPH_SEMANTIC_SCAN_BATCH).
    """
    relationships: List[Dict] = []

    batch = _semantic_scan_batch_size()
    max_scan = _semantic_scan_max_rels()
    # Stable order so SKIP/LIMIT paging does not duplicate or skip rows when the graph is static.
    paged_query = """
    MATCH (source:Entity)-[r]->(target:Entity)
    WHERE r.context IS NOT NULL AND r.context <> '' AND size(r.context) > 20
    WITH r, source, target
    ORDER BY coalesce(r.count, 0) DESC, size(r.context) DESC
    SKIP $skip LIMIT $limit
    RETURN source.name as source,
           target.name as target,
           type(r) as relationship_type,
           r.context as context,
           r.confidence as confidence,
           r.source_doc as source_doc,
           r.source_page as page,
           r.count as count
    """

    all_rels: List[Dict] = []
    try:
        with graph_session(driver) as session:
            skip = 0
            while len(all_rels) < max_scan:
                result = session.run(paged_query, {"skip": skip, "limit": batch})
                batch_rows = []
                for record in result:
                    batch_rows.append(
                        {
                            "source": record["source"],
                            "target": record["target"],
                            "relationship_type": record["relationship_type"],
                            "context": record.get("context", ""),
                            "confidence": record.get("confidence", "MEDIUM"),
                            "source_doc": record.get("source_doc", ""),
                            "page": record.get("page", 0),
                            "count": record.get("count", 1),
                        }
                    )
                if not batch_rows:
                    break
                all_rels.extend(batch_rows)
                skip += len(batch_rows)
                if len(batch_rows) < batch:
                    break
    except Exception as e:
        print(f"Error in semantic search: {e}")
        return []

    if not all_rels:
        return []

    try:
        embedding_func = get_embedding_function()
        contexts = [rel["context"] for rel in all_rels]
        context_embeddings = embedding_func.embed_documents(contexts)

        query_embedding_np = np.array(query_embedding)
        similarities = []

        for i, context_emb in enumerate(context_embeddings):
            context_emb_np = np.array(context_emb)
            dot_product = np.dot(query_embedding_np, context_emb_np)
            norm_product = np.linalg.norm(query_embedding_np) * np.linalg.norm(context_emb_np)
            if norm_product > 0:
                similarity = dot_product / norm_product
                distance = 1 - similarity
                similarities.append((distance, i))
            else:
                similarities.append((1.0, i))

        similarities.sort(key=lambda x: x[0])

        for distance, idx in similarities[:limit]:
            rel = all_rels[idx].copy()
            rel["semantic_score"] = distance
            relationships.append(rel)
    except Exception as e:
        print(f"Error in semantic search (embedding ranking): {e}")
        return []

    return relationships


def query_graph_for_entities(driver, entity_names: List[str], max_hops: int = 2, query_keywords: List[str] = None) -> Dict:
    """
    Query Neo4j to find entities and their relationships.
    
    Args:
        driver: Neo4j driver
        entity_names: List of entity names extracted from query
        max_hops: Maximum hops for path traversal
        query_keywords: Optional list of keywords from the original query for fallback search
    
    Returns:
        Dictionary with:
        - entities: List of found entities
        - relationships: List of relationships
        - paths: List of graph paths
    """
    if not entity_names and not query_keywords:
        return {"entities": [], "relationships": [], "paths": []}
    
    results = {
        "entities": [],
        "relationships": [],
        "paths": []
    }
    
    with graph_session(driver) as session:
        # Find entities matching query terms (case-insensitive)
        found_entities = []
        
        # Query 1: Find matching entities using exact matches and partial matches
        query1_exact = """
        MATCH (e:Entity)
        WHERE e.name IN $entity_names
        RETURN e.name as name, e.type as type, e.last_seen_in as source_doc, e.last_seen_page as page
        LIMIT 30
        """
        
        query1_contains = """
        MATCH (e:Entity)
        WHERE ANY(name IN $entity_names WHERE toLower(e.name) CONTAINS toLower(name))
        RETURN e.name as name, e.type as type, e.last_seen_in as source_doc, e.last_seen_page as page
        LIMIT 30
        """
        
        # Try exact matches first
        if entity_names:
            try:
                result = session.run(query1_exact, {"entity_names": entity_names})
                for record in result:
                    entity_data = {
                        "name": record["name"],
                        "type": record.get("type", "Entity"),
                        "source_doc": record.get("source_doc", ""),
                        "page": record.get("page", 0)
                    }
                    if entity_data not in found_entities:
                        found_entities.append(entity_data)
            except Exception as e:
                print(f"Error querying entities (exact): {e}")
            
            # Then try partial matches
            try:
                result = session.run(query1_contains, {"entity_names": entity_names})
                for record in result:
                    entity_data = {
                        "name": record["name"],
                        "type": record.get("type", "Entity"),
                        "source_doc": record.get("source_doc", ""),
                        "page": record.get("page", 0)
                    }
                    if entity_data not in found_entities:
                        found_entities.append(entity_data)
            except Exception as e:
                print(f"Error querying entities (contains): {e}")
        
        # Fallback: If no entities found, try keyword-based search
        if not found_entities and query_keywords:
            query1_keywords = """
            MATCH (e:Entity)
            WHERE ANY(keyword IN $keywords WHERE toLower(e.name) CONTAINS toLower(keyword))
            RETURN e.name as name, e.type as type, e.last_seen_in as source_doc, e.last_seen_page as page
            LIMIT 20
            """
            try:
                result = session.run(query1_keywords, {"keywords": query_keywords})
                for record in result:
                    entity_data = {
                        "name": record["name"],
                        "type": record.get("type", "Entity"),
                        "source_doc": record.get("source_doc", ""),
                        "page": record.get("page", 0)
                    }
                    if entity_data not in found_entities:
                        found_entities.append(entity_data)
            except Exception as e:
                print(f"Error querying entities (keywords): {e}")
        
        results["entities"] = found_entities
        
        if not found_entities:
            return results
        
        # Query 2: Find relationships between found entities (expanded to include neighbors)
        if found_entities:
            entity_names_list = [e["name"] for e in found_entities]
            
            # Find direct relationships - prioritize those with context matching query keywords
            query2_direct = """
            MATCH (source:Entity)-[r]->(target:Entity)
            WHERE source.name IN $entity_names OR target.name IN $entity_names
            RETURN source.name as source, 
                   target.name as target,
                   type(r) as relationship_type,
                   r.context as context,
                   r.confidence as confidence,
                   r.source_doc as source_doc,
                   r.source_page as page,
                   r.count as count
            ORDER BY 
                CASE 
                    WHEN r.context IS NOT NULL AND size(r.context) > 50 THEN 1 
                    ELSE 2 
                END,
                r.count DESC
            LIMIT 50
            """
            
            try:
                result = session.run(query2_direct, {"entity_names": entity_names_list})
                for record in result:
                    results["relationships"].append({
                        "source": record["source"],
                        "target": record["target"],
                        "relationship_type": record["relationship_type"],
                        "context": record.get("context", ""),
                        "confidence": record.get("confidence", "MEDIUM"),
                        "source_doc": record.get("source_doc", ""),
                        "page": record.get("page", 0),
                        "count": record.get("count", 1)
                    })
            except Exception as e:
                print(f"Error querying relationships: {e}")
            
            # Also find relationships to neighboring entities (1 hop away)
            query2_neighbors = """
            MATCH (source:Entity)-[r1]->(intermediate:Entity)-[r2]->(target:Entity)
            WHERE source.name IN $entity_names OR target.name IN $entity_names
            RETURN source.name as source, 
                   target.name as target,
                   type(r2) as relationship_type,
                   r2.context as context,
                   r2.confidence as confidence,
                   r2.source_doc as source_doc,
                   r2.source_page as page,
                   r2.count as count
            ORDER BY r2.count DESC
            LIMIT 20
            """
            
            try:
                result = session.run(query2_neighbors, {"entity_names": entity_names_list})
                for record in result:
                    rel_data = {
                        "source": record["source"],
                        "target": record["target"],
                        "relationship_type": record["relationship_type"],
                        "context": record.get("context", ""),
                        "confidence": record.get("confidence", "MEDIUM"),
                        "source_doc": record.get("source_doc", ""),
                        "page": record.get("page", 0),
                        "count": record.get("count", 1)
                    }
                    # Avoid duplicates
                    if rel_data not in results["relationships"]:
                        results["relationships"].append(rel_data)
            except Exception as e:
                print(f"Error querying neighbor relationships: {e}")
        
        # CRITICAL: Search relationships by context content (not just entity names)
        # This finds relationships where the context contains query keywords
        if query_keywords:
            query2_context_search = """
            MATCH (source:Entity)-[r]->(target:Entity)
            WHERE r.context IS NOT NULL AND r.context <> ''
            AND ANY(keyword IN $keywords WHERE toLower(r.context) CONTAINS toLower(keyword))
            RETURN source.name as source, 
                   target.name as target,
                   type(r) as relationship_type,
                   r.context as context,
                   r.confidence as confidence,
                   r.source_doc as source_doc,
                   r.source_page as page,
                   r.count as count
            ORDER BY r.count DESC, size(r.context) DESC
            LIMIT 30
            """
            
            try:
                result = session.run(query2_context_search, {"keywords": query_keywords})
                for record in result:
                    rel_data = {
                        "source": record["source"],
                        "target": record["target"],
                        "relationship_type": record["relationship_type"],
                        "context": record.get("context", ""),
                        "confidence": record.get("confidence", "MEDIUM"),
                        "source_doc": record.get("source_doc", ""),
                        "page": record.get("page", 0),
                        "count": record.get("count", 1)
                    }
                    # Avoid duplicates
                    if rel_data not in results["relationships"]:
                        results["relationships"].append(rel_data)
            except Exception as e:
                print(f"Error querying relationships by context: {e}")
        
        # Query 3: Find paths between entities (up to max_hops)
        if len(found_entities) >= 2:
            query3 = f"""
            MATCH path = (start:Entity)-[*1..{max_hops}]-(end:Entity)
            WHERE start.name IN $entity_names AND end.name IN $entity_names AND start <> end
            RETURN path
            LIMIT 10
            """
            
            try:
                result = session.run(query3, {"entity_names": entity_names_list})
                for record in result:
                    path = record["path"]
                    # Extract path information
                    nodes = [node["name"] for node in path.nodes if "name" in node]
                    rels = [rel.type for rel in path.relationships]
                    results["paths"].append({
                        "nodes": nodes,
                        "relationships": rels
                    })
            except Exception as e:
                print(f"Error querying paths: {e}")
    
    return results


def build_graph_context(graph_results: Dict, query_keywords: List[str] = None) -> str:
    """Build a text context from graph query results.
    
    Args:
        graph_results: Dictionary with entities, relationships, and paths
        query_keywords: Optional list of keywords from the query for relevance scoring
    """
    context_parts = []
    
    # Add entities
    if graph_results["entities"]:
        context_parts.append("## Entities Found:")
        for entity in graph_results["entities"][:15]:  # Increased limit
            entity_info = f"- {entity['name']} ({entity.get('type', 'Entity')})"
            # Don't include source names in context - they're shown separately
            context_parts.append(entity_info)
    
    # Add relationships with full context
    if graph_results["relationships"]:
        context_parts.append("\n## Relationships and Context:")
        # Sort by relevance: prioritize relationships with context, especially those with numbers/statistics
        def relevance_score(rel):
            score = 0
            context = rel.get("context", "").lower()
            context_len = len(context)
            
            # Heavily boost relationships with longer, meaningful context
            if context_len > 100:
                score += 20  # Long context likely has detailed information
            elif context_len > 50:
                score += 10
            elif context_len > 20:
                score += 5
            
            # Boost relationships with numbers, percentages, statistics
            if any(term in context for term in ["times", "percent", "%", "ratio", "prevalence", "rate", "frequency", "more", "less", "difference", "boys", "girls", "gender", "sex"]):
                score += 15
            if any(char.isdigit() for char in context):
                score += 10  # Numbers are very important
            # Look for specific patterns
            if "times more" in context or "times as" in context:
                score += 20  # Comparative statistics
            if "prevalence" in context or "statistic" in context:
                score += 15
            
            # Boost by count and confidence
            score += rel.get("count", 0) * 2
            if rel.get("confidence") == "HIGH":
                score += 5
            elif rel.get("confidence") == "MEDIUM":
                score += 2
            
            return score
        
        # Also boost relationships that match query keywords
        query_keywords_lower = [k.lower() for k in query_keywords] if query_keywords else []
        
        def enhanced_relevance_score(rel):
            base_score = relevance_score(rel)
            context = rel.get("context", "").lower()
            
            # Boost if context contains query-specific keywords
            for keyword in query_keywords_lower:
                if keyword in context:
                    base_score += 10  # Significant boost for query-relevant context
                # Also check entity names
                if keyword in rel.get("source", "").lower() or keyword in rel.get("target", "").lower():
                    base_score += 5
            
            return base_score
        
        sorted_rels = sorted(
            graph_results["relationships"], 
            key=enhanced_relevance_score,
            reverse=True
        )
        
        for rel in sorted_rels[:25]:  # Increased limit to 25
            rel_info = f"- {rel['source']} --[{rel['relationship_type']}]--> {rel['target']}"
            if rel.get("context"):
                # Include full context (up to 800 chars) - this is where the actual answer text is
                context_text = rel['context']
                # Prioritize longer contexts (they contain more information)
                if len(context_text) > 50:  # Only show if context is meaningful (not just "sentence")
                    if len(context_text) > 800:
                        context_text = context_text[:800] + "..."
                    rel_info += f"\n  Context: {context_text}"
                else:
                    # For very short contexts, still show but note it's brief
                    rel_info += f"\n  Context: {context_text} (brief)"
            # Don't include source names in context - they're shown separately in Sources section
            context_parts.append(rel_info)
    
    # Add paths
    if graph_results["paths"]:
        context_parts.append("\n## Graph Paths:")
        for path in graph_results["paths"][:5]:  # Limit to top 5 paths
            path_str = " -> ".join(path["nodes"])
            context_parts.append(f"- {path_str}")
    
    return "\n".join(context_parts)


def build_hybrid_context_display(vector_text: str, graph_text: str) -> str:
    """Format vector + graph blocks the same way as in the hybrid RAG prompt (for eval / debugging)."""
    v = (vector_text or "").strip()
    g = (graph_text or "").strip()
    v_block = v if v else "(No matching passages from the document index.)"
    g_block = g if g else "(No knowledge-graph matches for this query.)"
    return (
        "## Retrieved document passages (vector search)\n"
        f"{v_block}\n\n"
        "## Knowledge graph\n"
        f"{g_block}"
    )


def _hybrid_vector_passages(vector_db: Any, query_text: str, k: int = 3) -> Tuple[str, List[Dict]]:
    """Top-k Chroma chunks as markdown + API-style source entries (metadata includes type=vector_chunk)."""
    if vector_db is None:
        return "", []
    try:
        results = vector_db.similarity_search_with_score(query_text, k=k)
    except Exception as e:
        print(f"Warning: Hybrid vector retrieval failed: {e}")
        return "", []
    if not results:
        return "", []
    parts: List[str] = []
    sources: List[Dict] = []
    for i, (doc, score) in enumerate(results, start=1):
        text = doc.page_content or ""
        parts.append(f"### Passage {i}\n{text}")
        source_path = (doc.metadata or {}).get("source", "") if doc.metadata else ""
        pdf_url = None
        filename = None
        if source_path:
            pdf_url = f"/api/pdf?file={quote(source_path)}"
            filename = os.path.basename(source_path)
        md = dict(doc.metadata) if doc.metadata else {}
        md["type"] = "vector_chunk"
        sources.append(
            {
                "content": text[:200] + "..." if len(text) > 200 else text,
                "score": float(score),
                "metadata": md,
                "pdf_url": pdf_url,
                "filename": filename,
            }
        )
    return "\n\n".join(parts), sources


def query_graph_rag(
    query_text: str,
    model: ChatOpenAI,
    driver,
    return_metrics: bool = False,
    vector_db: Any = None,
    vector_top_k: int = 3,
) -> Tuple[str, List[Dict], Optional[Dict]]:
    """
    Hybrid Graph + Vector RAG when ``vector_db`` is provided (e.g. Chroma): top ``vector_top_k``
    document passages are combined with knowledge-graph context for one LLM call.

    Args:
        query_text: User query
        model: LLM model for answer generation
        driver: Neo4j driver
        return_metrics: Whether to return performance metrics
        vector_db: Optional LangChain vector store (e.g. Chroma). If None, graph-only (legacy).
        vector_top_k: Number of vector chunks to merge (default 3).

    Returns:
        Tuple of (answer, sources, metrics)
    """
    import time
    start_time = time.time()
    
    # Step 1: Extract entities from query
    query_entities = find_entities_in_query(query_text, model)
    
    # Step 1.5: Extract keywords from query for fallback search and filtering
    # Simple keyword extraction - look for important terms
    keywords = []
    query_lower = query_text.lower()
    important_terms = [
        "autism", "autistic", "asc", "asd", "prevalence", "statistics", "number", "people", 
        "boys", "girls", "gender", "sex", "difference", "different", "affect", "symptoms",
        "diagnosis", "diagnose", "diagnosed", "treatment", "research", "study", "epidemiology", "rate", "percentage",
        "severity", "intervention", "therapy", "behavior", "social", "communication",
        "cure", "curable", "treat", "prevent", "manage", "support", "help", "improve",
        "age", "ages", "month", "months", "year", "years", "old", "older", "younger", "early", "late",
        "two", "three", "four", "five", "six", "18", "24", "36", "before", "after", "by age"
    ]
    for term in important_terms:
        if term in query_lower:
            keywords.append(term)
    
    # Also extract words from the query (simple tokenization)
    query_words = re.findall(r'\b\w+\b', query_lower)
    keywords.extend([w for w in query_words if len(w) > 2])  # Changed to > 2 to catch "age", "two", etc.
    keywords = list(set(keywords))  # Remove duplicates
    
    # Step 2: Query graph with both entities and keywords (traditional graph traversal)
    graph_results = query_graph_for_entities(driver, query_entities, max_hops=2, query_keywords=keywords[:10])
    
    # Step 2.5: ALSO perform semantic search on relationship contexts (like Vector RAG)
    # This allows finding relevant information even without exact entity matches
    try:
        embedding_func = get_embedding_function()
        query_embedding = embedding_func.embed_query(query_text)
        semantic_relationships = semantic_search_relationships(driver, query_text, query_embedding, limit=20)
        
        # Merge semantic search results with graph traversal results
        # Add semantic relationships to the results, avoiding duplicates
        existing_rel_keys = set()
        for rel in graph_results["relationships"]:
            key = (rel.get("source"), rel.get("target"), rel.get("relationship_type"), rel.get("source_doc"), rel.get("page"))
            existing_rel_keys.add(key)
        
        for sem_rel in semantic_relationships:
            key = (sem_rel.get("source"), sem_rel.get("target"), sem_rel.get("relationship_type"), sem_rel.get("source_doc"), sem_rel.get("page"))
            if key not in existing_rel_keys:
                # Mark as semantically found
                sem_rel["found_by"] = "semantic_search"
                graph_results["relationships"].append(sem_rel)
                existing_rel_keys.add(key)
        
        # Sort all relationships by semantic score if available, otherwise by count
        graph_results["relationships"].sort(key=lambda x: (
            x.get("semantic_score", 1.0),  # Lower semantic score = better
            -x.get("count", 0)  # Higher count = better
        ))
        
    except Exception as e:
        print(f"Warning: Semantic search failed, using only graph traversal: {e}")
        # Continue with just graph traversal results
    
    # Step 3: Build context from graph (pass keywords for relevance scoring)
    graph_context = build_graph_context(graph_results, query_keywords=keywords)

    # Step 3.5: Vector passages (hybrid) — top-k chunks from the same index as Vector RAG
    vector_context_body, vector_sources = _hybrid_vector_passages(vector_db, query_text, k=vector_top_k)
    combined_context = build_hybrid_context_display(vector_context_body, graph_context)

    if not graph_context.strip() and not vector_context_body.strip():
        answer = (
            "I couldn't find relevant information in the knowledge graph or document index for your query. "
            "Please try rephrasing your question or using more specific terms."
        )
        sources = []
        query_time = time.time() - start_time

        if return_metrics:
            return answer, sources, {"response_time": query_time}
        return answer, sources

    # Step 4: Generate answer using LLM (vector + graph context together)
    prompt_template = ChatPromptTemplate.from_template("""
You are an expert assistant answering questions about autism research. You are given (1) retrieved passages from the document index and (2) structured knowledge-graph information. Use BOTH sources together to give a direct, clear, and comprehensive answer.

{combined_context}

---

Question: {question}

CRITICAL INSTRUCTIONS:
1. Use BOTH the vector passages and the graph section when they contain relevant information. Prefer agreement between them; if they conflict, favor the more specific evidence.

2. READ THE GRAPH RELATIONSHIP CONTEXT FIELDS CAREFULLY — they contain text from research papers.

3. DO NOT mention source file names, article titles, author names, or PDF filenames in your answer.

4. DO NOT say nothing is available if EITHER section contains relevant material.

5. For prevalence, numbers, or statistics: extract exact figures from whichever source provides them.

6. Present information as plain facts, not as "the graph shows" or "the passage says" — state the facts directly.

7. NEVER include phrases like "from [filename]" or "according to [article]" in your answer.

Answer:
""")

    prompt = prompt_template.format(combined_context=combined_context, question=query_text)
    # ChatOpenAI expects messages format, so we convert the prompt to messages
    messages = [("human", prompt)]
    response_obj = model.invoke(messages)
    answer = response_obj.content if hasattr(response_obj, 'content') else str(response_obj)
    
    # Step 5: Build sources — vector chunks first, then graph-ranked sources
    sources: List[Dict] = list(vector_sources)
    seen_sources = set()
    query_lower = query_text.lower()
    query_terms = set(re.findall(r'\b\w+\b', query_lower))
    
    # Score sources based on query relevance
    def score_source_relevance(source_item, source_type="entity"):
        """Score how relevant a source is to the query."""
        score = 0.0
        content_lower = ""
        
        if source_type == "entity":
            entity_name = source_item.get("name", "").lower()
            entity_type = source_item.get("type", "").lower()
            content_lower = f"{entity_name} {entity_type}"
        elif source_type == "relationship":
            source_entity = source_item.get("source", "").lower()
            target_entity = source_item.get("target", "").lower()
            context = source_item.get("context", "").lower()
            rel_type = source_item.get("relationship_type", "").lower()
            content_lower = f"{source_entity} {target_entity} {context} {rel_type}"
        
        # Check for exact query term matches (higher weight)
        for term in query_terms:
            if len(term) > 3:  # Only meaningful terms
                # Exact match in context gets highest weight
                if term in content_lower:
                    if source_type == "relationship" and term in context:
                        score += 10.0  # Context match is very important
                    else:
                        score += 5.0
                # Partial matches in entity names
                elif term in source_item.get("source", "").lower() or term in source_item.get("target", "").lower():
                    score += 3.0
        
        # Boost relationships with longer, meaningful context (more information)
        if source_type == "relationship":
            context = source_item.get("context", "")
            context_len = len(context)
            if context_len > 100:
                score += 8.0
            elif context_len > 50:
                score += 4.0
            elif context_len > 20:
                score += 2.0
            
            # Extra boost if context contains query-specific important terms
            context_lower = context.lower()
            important_query_terms = ["cure", "treatment", "therapy", "intervention", "prevent", "manage", "support"]
            for important_term in important_query_terms:
                if important_term in query_lower and important_term in context_lower:
                    score += 15.0  # Very high boost for query-specific matches
            
            # CRITICAL: If this relationship was found via semantic search, use its semantic score
            # Semantic scores are distances (lower = better), so invert for relevance scoring
            if "semantic_score" in source_item:
                semantic_score = source_item["semantic_score"]
                # Convert semantic distance to relevance score (lower distance = higher relevance)
                # Semantic scores are typically 0.2-0.8, so we scale appropriately
                semantic_relevance = (1.0 - semantic_score) * 50.0  # Scale to 0-50 range
                score += semantic_relevance  # This is the primary scoring mechanism for semantic matches
        
        # Boost by confidence
        if source_item.get("confidence") == "HIGH":
            score += 5.0
        elif source_item.get("confidence") == "MEDIUM":
            score += 2.0
        
        # Boost by count (more frequently seen relationships might be more relevant)
        count = source_item.get("count", 0)
        if count > 0:
            score += min(count * 0.5, 5.0)  # Cap at 5.0
        
        return score
    
    # Collect and score all potential sources
    scored_sources = []
    
    # Score entities
    for entity in graph_results["entities"]:
        source_key = (entity.get("source_doc", ""), entity.get("page", 0))
        if source_key not in seen_sources and entity.get("source_doc"):
            score = score_source_relevance(entity, "entity")
            scored_sources.append({
                "item": entity,
                "type": "entity",
                "score": score,
                "source_key": source_key
            })
    
    # Score relationships (prioritize those with meaningful context)
    for rel in graph_results["relationships"]:
        source_key = (rel.get("source_doc", ""), rel.get("page", 0))
        if source_key not in seen_sources and rel.get("source_doc"):
            score = score_source_relevance(rel, "relationship")
            scored_sources.append({
                "item": rel,
                "type": "relationship",
                "score": score,
                "source_key": source_key
            })
    
    # Sort by relevance score and take top sources
    scored_sources.sort(key=lambda x: x["score"], reverse=True)
    
    # Take top 7-10 most relevant sources
    top_sources = scored_sources[:10]
    
    # Build final source list
    for source_data in top_sources:
        source_item = source_data["item"]
        source_type = source_data["type"]
        source_key = source_data["source_key"]
        
        if source_key in seen_sources:
            continue
        
        seen_sources.add(source_key)
        source_path = source_item.get("source_doc", "")
        pdf_url = f"/api/pdf?file={quote(source_path)}"
        filename = os.path.basename(source_path)
        
        if source_type == "entity":
            content = f"Entity: {source_item['name']} ({source_item.get('type', 'Entity')})"
            metadata = {
                "source": source_path,
                "page": source_item.get("page", 0),
                "type": "graph_entity"
            }
        else:  # relationship
            rel_text = f"{source_item['source']} --[{source_item['relationship_type']}]--> {source_item['target']}"
            if source_item.get("context"):
                context_preview = source_item['context'][:200]
                if len(source_item['context']) > 200:
                    context_preview += "..."
                rel_text += f": {context_preview}"
            content = rel_text
            metadata = {
                "source": source_path,
                "page": source_item.get("page", 0),
                "type": "graph_relationship",
                "relationship_type": source_item["relationship_type"]
            }
        
        # Normalize score to distance format (lower is better, like Vector RAG)
        raw_score = float(source_data["score"])
        source_item = source_data["item"]
        
        # If this source has a semantic score, use it directly (it's already a distance)
        if source_type == "relationship" and "semantic_score" in source_item:
            display_distance = source_item["semantic_score"]
        else:
            # For non-semantic sources, convert relevance score to distance
            # Higher relevance score = lower distance
            max_possible_score = 100.0  # Increased to account for semantic scoring
            normalized_distance = max(0.0, 1.0 - (raw_score / max_possible_score))
            # Clamp to reasonable range (0.2 to 1.0 for display)
            display_distance = max(0.2, min(1.0, normalized_distance))
        
        sources.append({
            "content": content,
            "score": display_distance,  # Lower score = more relevant (like vector RAG)
            "metadata": metadata,
            "pdf_url": pdf_url,
            "filename": filename
        })
    
    query_time = time.time() - start_time
    
    if return_metrics:
        return answer, sources, {"response_time": query_time}
    
    return answer, sources




