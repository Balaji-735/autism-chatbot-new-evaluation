"use client"

import { useState } from "react"
import { Button } from "@/components/ui/button"
import { Textarea } from "@/components/ui/textarea"
import { queryRAG, queryGraphRAG, type QueryResponse, type Source, getPdfUrl } from "@/lib/api"
import { Send, Loader2, Network, Database, FileText, ExternalLink } from "lucide-react"

// Helper to format response text with proper bullet point handling
const formatResponse = (text: string) => {
  const lines = text.split('\n')
  const elements: React.ReactNode[] = []
  let currentList: string[] = []
  let keyIndex = 0

  const flushList = () => {
    if (currentList.length > 0) {
      elements.push(
        <ul key={`list-${keyIndex++}`} className="list-disc list-inside mb-3 space-y-1">
          {currentList.map((item, i) => (
            <li key={i} className="leading-relaxed">{item}</li>
          ))}
        </ul>
      )
      currentList = []
    }
  }

  for (const line of lines) {
    const trimmedLine = line.trim()
    if (!trimmedLine) {
      flushList()
      continue
    }

    // Check if line is a bullet point (starts with *, -, or •)
    const bulletMatch = trimmedLine.match(/^[\*\-•]\s+(.+)$/)
    if (bulletMatch) {
      currentList.push(bulletMatch[1])
    } else {
      flushList()
      elements.push(
        <p key={`para-${keyIndex++}`} className="mb-3 last:mb-0 leading-relaxed">
          {trimmedLine}
        </p>
      )
    }
  }

  flushList() // Flush any remaining list items
  return elements
}

export default function Home() {
  const [query, setQuery] = useState("")
  const [graphResponse, setGraphResponse] = useState<QueryResponse | null>(null)
  const [vectorResponse, setVectorResponse] = useState<QueryResponse | null>(null)
  const [isLoadingGraph, setIsLoadingGraph] = useState(false)
  const [isLoadingVector, setIsLoadingVector] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!query.trim() || isLoadingVector || isLoadingGraph) return

    const question = query.trim()
    setError(null)
    setIsLoadingGraph(true)
    setIsLoadingVector(true)

    // Query both systems in parallel
    const vectorPromise = queryRAG(question).catch((err) => {
      const errorMessage = err instanceof Error ? err.message : "An error occurred"
      return {
        answer: `Sorry, I encountered an error: ${errorMessage}. Please make sure the backend server is running.`,
        sources: []
      } as QueryResponse
    })

    const graphPromise = queryGraphRAG(question).catch((err) => {
      const errorMessage = err instanceof Error ? err.message : "An error occurred"
      return {
        answer: `Sorry, I encountered an error: ${errorMessage}. Please make sure Neo4j is running and the graph is populated.`,
        sources: []
      } as QueryResponse
    })

    try {
      const [vectorRes, graphRes] = await Promise.all([vectorPromise, graphPromise])
      setVectorResponse(vectorRes)
      setGraphResponse(graphRes)
    } catch (err) {
      const errorMessage = err instanceof Error ? err.message : "An error occurred"
      setError(errorMessage)
    } finally {
      setIsLoadingVector(false)
      setIsLoadingGraph(false)
    }
  }

  // Render a RAG card
  const renderRAGCard = (
    title: string,
    icon: React.ReactNode,
    response: QueryResponse | null,
    isLoading: boolean
  ) => {
    return (
      <div className="rag-card">
        {/* Header - Fixed, doesn't scroll */}
        <div className="rag-card-header">
          <div className="rag-card-title">
            {icon}
            <span>{title}</span>
          </div>
        </div>

        {/* Query Pill - Fixed, doesn't scroll */}
        {query && (
          <div className="rag-card-query">
            <div className="query-pill">{query}</div>
          </div>
        )}

        {/* Response Body - Scrollable */}
        <div className="rag-card-body">
          {isLoading ? (
            <div className="loading-state">
              <Loader2 className="animate-spin" size={32} />
              <p>Processing...</p>
            </div>
          ) : !response ? (
            <div className="empty-state">
              <p>Ask a question to see results</p>
            </div>
          ) : (
            <div className="response-content">
              <div className="answer-text">{formatResponse(response.answer)}</div>

              {/* Sources Section */}
              {response.sources && response.sources.length > 0 && (
                <div className="sources-section">
                  <div className="sources-header">
                    <FileText size={14} />
                    <span>Sources ({response.sources.length})</span>
                  </div>
                  <div className="sources-list">
                    {response.sources.map((source, idx) => {
                      let pdfUrl: string | null = null
                      const API_BASE_URL =
                        process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000"

                      if (source.pdf_url) {
                        pdfUrl = getPdfUrl(source.pdf_url)
                      }

                      if (!pdfUrl && source.metadata?.source) {
                        try {
                          const sourcePath = source.metadata.source
                          if (sourcePath) {
                            const normalizedPath = sourcePath.replace(/\\/g, "/")
                            const encodedPath = encodeURIComponent(normalizedPath)
                            pdfUrl = `${API_BASE_URL}/api/pdf?file=${encodedPath}`
                          }
                        } catch (error) {
                          console.error("Error constructing PDF URL:", error)
                        }
                      }

                      const displayName =
                        source.filename ||
                        (source.metadata.source
                          ? source.metadata.source.split("/").pop()?.split("\\").pop()
                          : `Source ${idx + 1}`)

                      return (
                        <div key={idx} className="source-item">
                          <div className="source-header-row">
                            {pdfUrl ? (
                              <a
                                href={pdfUrl}
                                target="_blank"
                                rel="noopener noreferrer"
                                className="source-link"
                              >
                                {displayName}
                                <ExternalLink size={14} />
                                {source.metadata.page !== undefined && (
                                  <span className="page-number">
                                    Page {source.metadata.page + 1}
                                  </span>
                                )}
                              </a>
                            ) : (
                              <span className="source-name">
                                {displayName}
                                {source.metadata.page !== undefined && (
                                  <span className="page-number">
                                    Page {source.metadata.page + 1}
                                  </span>
                                )}
                              </span>
                            )}
                          </div>
                          <p className="source-content">{source.content}</p>
                          {source.score !== undefined && source.score > 0 && (
                            <p className="source-score">
                              Distance: {source.score.toFixed(3)}
                            </p>
                          )}
                        </div>
                      )
                    })}
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    )
  }

  return (
    <div className="page-container">
      <div className="page-content">
        {/* Header */}
        <header className="page-header">
          <h1 className="page-title">Autism Research Chatbot</h1>
          <p className="page-subtitle">
            Compare Graph RAG and Vector RAG side by side
          </p>
        </header>

        {/* Query Input */}
        <div className="query-section">
          <form onSubmit={handleSubmit} className="query-form">
            <Textarea
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Ask a question about autism research..."
              className="query-input"
              rows={3}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault()
                  handleSubmit(e)
                }
              }}
              disabled={isLoadingVector || isLoadingGraph}
            />
            <Button
              type="submit"
              disabled={isLoadingVector || isLoadingGraph || !query.trim()}
              className="query-submit-btn"
            >
              {isLoadingVector || isLoadingGraph ? (
                <Loader2 className="animate-spin" size={20} />
              ) : (
                <>
                  <Send size={20} />
                  <span>Ask</span>
                </>
              )}
            </Button>
          </form>

          {error && (
            <div className="error-message">
              {error}
            </div>
          )}
        </div>

        {/* Results Grid */}
        <div className="results-grid">
          {/* Graph RAG Column */}
          {renderRAGCard(
            "Graph RAG",
            <Network size={20} />,
            graphResponse,
            isLoadingGraph
          )}

          {/* Vector RAG Column */}
          {renderRAGCard(
            "Vector RAG",
            <Database size={20} />,
            vectorResponse,
            isLoadingVector
          )}
        </div>
      </div>
    </div>
  )
}
