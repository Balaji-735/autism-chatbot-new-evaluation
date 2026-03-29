"""
Check what progress was made in the graph population.
"""
from get_graph_db import get_graph_db, graph_session

def check_progress():
    """Check what data exists in Neo4j."""
    driver = get_graph_db()
    if driver is None:
        print("Could not connect to Neo4j. Please start Neo4j first.")
        return
    
    with graph_session(driver) as session:
        # Count nodes
        node_result = session.run("MATCH (n) RETURN count(n) as count")
        node_count = node_result.single()["count"]
        
        # Count relationships
        rel_result = session.run("MATCH ()-[r]->() RETURN count(r) as count")
        rel_count = rel_result.single()["count"]
        
        # Count unique documents processed
        doc_result = session.run("""
            MATCH (n:Entity)
            WHERE n.last_seen_in IS NOT NULL
            RETURN count(DISTINCT n.last_seen_in) as doc_count
        """)
        doc_count = doc_result.single()["doc_count"]
        
        # Get document list
        docs_result = session.run("""
            MATCH (n:Entity)
            WHERE n.last_seen_in IS NOT NULL
            RETURN DISTINCT n.last_seen_in as doc, 
                   max(n.last_seen_page) as max_page,
                   count(DISTINCT n.last_seen_page) as pages
            ORDER BY doc
        """)
        
        # Get entity type distribution
        type_result = session.run("""
            MATCH (n:Entity)
            RETURN n.type as type, count(*) as count
            ORDER BY count DESC
            LIMIT 10
        """)
        
        # Get relationship type distribution
        rel_type_result = session.run("""
            MATCH ()-[r]->()
            RETURN type(r) as rel_type, count(*) as count
            ORDER BY count DESC
            LIMIT 10
        """)
        
        print("=" * 60)
        print("GRAPH POPULATION PROGRESS")
        print("=" * 60)
        print(f"\nTotal Nodes: {node_count:,}")
        print(f"Total Relationships: {rel_count:,}")
        print(f"Documents Processed: {doc_count}")
        
        print(f"\n{'='*60}")
        print("Entity Types (Top 10):")
        print(f"{'='*60}")
        for record in type_result:
            print(f"  {record['type']}: {record['count']:,}")
        
        print(f"\n{'='*60}")
        print("Relationship Types (Top 10):")
        print(f"{'='*60}")
        for record in rel_type_result:
            print(f"  {record['rel_type']}: {record['count']:,}")
        
        print(f"\n{'='*60}")
        print("Documents Processed:")
        print(f"{'='*60}")
        docs_list = list(docs_result)
        for i, record in enumerate(docs_list[:20], 1):  # Show first 20
            doc_name = record['doc'].split('\\')[-1] if '\\' in record['doc'] else record['doc'].split('/')[-1]
            print(f"  {i}. {doc_name}")
            print(f"     Pages: {record['pages']}, Max page: {record['max_page']}")
        
        if len(docs_list) > 20:
            print(f"  ... and {len(docs_list) - 20} more documents")
        
        print(f"\n{'='*60}")
        print(f"Summary: {node_count:,} nodes and {rel_count:,} relationships from {doc_count} documents")
        print(f"{'='*60}\n")

if __name__ == "__main__":
    check_progress()
