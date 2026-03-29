from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from get_embedding_function import get_embedding_function
from get_graph_db import get_graph_db
from graph_rag import query_graph_rag
from typing import Optional, List, Dict
import os
import time
from urllib.parse import quote
import json
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

app = FastAPI(title="Autism Chatbot API", version="1.0.0")

# CORS middleware
# For local development, allow all origins so the frontend can run on any port (3000, 3001, 3003, etc.)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

CHROMA_PATH = "chroma"
DATA_PATH = "data"

# Cerebras API Configuration - loaded from .env file
CEREBRAS_API_BASE = os.getenv("CEREBRAS_API_BASE", "https://api.cerebras.ai/v1")
BASE_MODEL_NAME = os.getenv("BASE_MODEL_NAME", "llama-3.3-70b")

PROMPT_TEMPLATE = """
Answer the question based only on the following context:

{context}

---

Answer the question based on the above context: {question}
"""

# Initialize DB and model (singleton / cached pattern)
_embedding_function = None
_db = None
_graph_db = None
# Cache model
_model: Optional[ChatOpenAI] = None


def get_db():
    global _db, _embedding_function
    if _db is None:
        _embedding_function = get_embedding_function()
        _db = Chroma(persist_directory=CHROMA_PATH, embedding_function=_embedding_function)
    return _db


def get_model(model_name: Optional[str] = None):
    """Get (and cache) a Cerebras model."""
    global _model
    if _model is None:
        model_to_use = model_name or BASE_MODEL_NAME
        # Load API key from .env file
        api_key = os.getenv("CEREBRAS_API_KEY")
        if not api_key or api_key == "your-cerebras-api-key-here":
            raise ValueError("CEREBRAS_API_KEY must be set in .env file. Please add your API key to the .env file.")
        _model = ChatOpenAI(
            model=model_to_use,
            temperature=0.0,
            api_key=api_key,
            base_url=CEREBRAS_API_BASE,
            max_tokens=4096
        )
    return _model


def get_graph_driver():
    """Get Neo4j graph database driver (singleton pattern)."""
    global _graph_db
    if _graph_db is None:
        _graph_db = get_graph_db()
    return _graph_db


class QueryRequest(BaseModel):
    question: str


class QueryResponse(BaseModel):
    answer: str
    sources: list[dict] = []


def query_rag(query_text: str, db, model, return_metrics: bool = False):
    """Query the RAG system and return response with sources."""
    start_time = time.time()
    
    # Search the DB.
    results = db.similarity_search_with_score(query_text, k=5)

    # Check if database is empty or no results found
    if not results or len(results) == 0:
        answer = "I couldn't find any relevant information in the knowledge base. The vector database appears to be empty. Please ensure that documents have been indexed by running the document ingestion process."
        query_time = time.time() - start_time
        if return_metrics:
            return answer, [], {"response_time": query_time}
        return answer, []

    # Extract sources
    sources = []
    for doc, score in results:
        source_path = doc.metadata.get("source", "")
        # Create URL for PDF file
        pdf_url = None
        filename = None
        if source_path:
            # Use the source path as-is (it should be relative to project root or absolute)
            # URL encode the path for safety
            pdf_url = f"/api/pdf?file={quote(source_path)}"
            filename = os.path.basename(source_path)
        
        source_info = {
            "content": doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content,
            "score": float(score),
            "metadata": doc.metadata,
            "pdf_url": pdf_url,  # Will be None if source_path is empty
            "filename": filename
        }
        sources.append(source_info)

    context_text = "\n\n---\n\n".join([doc.page_content for doc, _score in results])
    
    # Check if context is empty (shouldn't happen if results exist, but safety check)
    if not context_text or not context_text.strip():
        answer = "I found sources but couldn't extract meaningful context from them. Please try rephrasing your question."
        query_time = time.time() - start_time
        if return_metrics:
            return answer, sources, {"response_time": query_time}
        return answer, sources
    
    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    prompt = prompt_template.format(context=context_text, question=query_text)

    # ChatOpenAI expects messages format, so we convert the prompt to messages
    messages = [("human", prompt)]
    try:
        response_obj = model.invoke(messages)
        response_text = response_obj.content if hasattr(response_obj, 'content') else str(response_obj)
        
        # Check if response is empty or None
        if not response_text or not response_text.strip():
            response_text = "I couldn't generate a response. Please try rephrasing your question or check if the API key is correctly configured."
    except Exception as e:
        response_text = f"I encountered an error while generating a response: {str(e)}. Please check the API configuration and try again."
    
    query_time = time.time() - start_time
    
    if return_metrics:
        return response_text, sources, {"response_time": query_time}
    
    return response_text, sources


@app.get("/")
def root():
    return {"message": "Autism Chatbot API", "status": "running"}


@app.get("/health")
def health_check():
    """Health check endpoint - simple response for local development."""
    return {
        "status": "healthy",
        "service": "autism-chatbot-backend",
    }


@app.get("/api/pdf")
async def serve_pdf(file: str):
    """Serve PDF files from the data directory."""
    if not file:
        raise HTTPException(status_code=400, detail="File parameter is required")
    
    # Decode URL-encoded path
    from urllib.parse import unquote
    file_path_input = unquote(file)
    
    # Get absolute paths for security checks
    project_root = os.path.abspath(os.path.dirname(__file__))
    data_path = os.path.abspath(os.path.join(project_root, DATA_PATH))
    
    # Normalize path separators (handle both Windows and Unix)
    file_path_input = file_path_input.replace("\\", os.sep).replace("/", os.sep)
    
    # Handle the file path
    if os.path.isabs(file_path_input):
        # If absolute path provided, normalize it
        file_path = os.path.normpath(file_path_input)
    else:
        # If relative path, resolve relative to project root first
        file_path = os.path.normpath(os.path.join(project_root, file_path_input))
        
        # If file doesn't exist, try with just the filename in data directory
        if not os.path.exists(file_path):
            filename = os.path.basename(file_path_input)
            file_path = os.path.normpath(os.path.join(data_path, filename))
    
    # Convert to absolute path for security check
    file_path = os.path.abspath(file_path)
    data_path_abs = os.path.abspath(data_path)
    
    # Security check: ensure file is within data directory
    try:
        # Check that the file path is within the data directory
        common_path = os.path.commonpath([file_path, data_path_abs])
        if common_path != data_path_abs:
            raise HTTPException(status_code=403, detail="Access denied: file must be in data directory")
    except (ValueError, OSError) as e:
        # Paths don't share a common path or other error
        raise HTTPException(status_code=403, detail="Access denied: invalid path")
    
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail=f"PDF file not found: {os.path.basename(file_path)}")
    
    if not file_path.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="File must be a PDF")
    
    return FileResponse(
        file_path,
        media_type="application/pdf",
        filename=os.path.basename(file_path),
        headers={"Content-Disposition": f'inline; filename="{os.path.basename(file_path)}"'}
    )


@app.post("/api/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """Query the Vector RAG system with a question."""
    if not request.question or not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    try:
        db = get_db()
        model = get_model()
        answer, sources = query_rag(request.question.strip(), db, model)
        return QueryResponse(answer=answer, sources=sources)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing query: {str(e)}")


@app.post("/api/query-graph", response_model=QueryResponse)
async def query_graph(request: QueryRequest):
    """Hybrid RAG: top-3 vector chunks + knowledge graph context, single LLM answer."""
    if not request.question or not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    try:
        driver = get_graph_driver()
        if driver is None:
            raise HTTPException(status_code=503, detail="Graph database is not available. Please ensure Neo4j is running.")
        
        model = get_model()
        db = get_db()
        answer, sources = query_graph_rag(
            request.question.strip(),
            model,
            driver,
            vector_db=db,
            vector_top_k=3,
        )
        return QueryResponse(answer=answer, sources=sources)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing graph query: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

