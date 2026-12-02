import { useState, useEffect, useRef } from 'react'

const API = import.meta.env.VITE_API_URL || '/api'

function ConfidenceGauge({ value }) {
  const pct = Math.round(value * 100)
  const r = 15, circ = 2 * Math.PI * r
  const offset = circ - (value * circ)
  const color = pct >= 70 ? '#22c55e' : pct >= 40 ? '#eab308' : '#ef4444'
  return (
    <div className="confidence-gauge">
      <svg width="36" height="36" viewBox="0 0 36 36">
        <circle className="bg" cx="18" cy="18" r={r} />
        <circle className="fill" cx="18" cy="18" r={r}
          stroke={color} strokeDasharray={circ} strokeDashoffset={offset} />
      </svg>
      <span className="confidence-value" style={{ color }}>{pct}%</span>
    </div>
  )
}

export default function App() {
  const [documents, setDocuments] = useState([])
  const [selectedDocId, setSelectedDocId] = useState(null)
  const [messages, setMessages] = useState([])
  const [input, setInput] = useState('')
  const [mode, setMode] = useState('simple') // 'simple' or 'agent'
  const [uploading, setUploading] = useState(false)
  const [asking, setAsking] = useState(false)
  const [error, setError] = useState('')
  const [dragOver, setDragOver] = useState(false)
  const [benchmarking, setBenchmarking] = useState(false)
  const [benchmarkData, setBenchmarkData] = useState(null)
  const chatRef = useRef(null)
  const fileRef = useRef(null)

  useEffect(() => { fetchDocs() }, [])
  useEffect(() => { chatRef.current?.scrollTo({ top: chatRef.current.scrollHeight, behavior: 'smooth' }) }, [messages, asking])
  useEffect(() => { if (error) { const t = setTimeout(() => setError(''), 5000); return () => clearTimeout(t) } }, [error])

  async function fetchDocs() {
    try { const r = await fetch(`${API}/documents`); if (r.ok) setDocuments(await r.json()) } catch {}
  }

  async function handleRunBenchmark() {
    if (documents.length === 0) { setError('Upload a document first to benchmark.'); return }
    setBenchmarking(true); setError('')
    try {
      const r = await fetch(`${API}/benchmark`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ document_id: selectedDocId }),
      })
      if (!r.ok) throw new Error((await r.json()).detail || 'Benchmark failed')
      setBenchmarkData(await r.json())
    } catch (e) { setError(e.message) } finally { setBenchmarking(false) }
  }

  async function handleUpload(file) {
    if (!file || !file.name.toLowerCase().endsWith('.pdf')) { setError('Please select a PDF file.'); return }
    setUploading(true); setError('')
    try {
      const fd = new FormData(); fd.append('file', file)
      const r = await fetch(`${API}/upload`, { method: 'POST', body: fd })
      if (!r.ok) throw new Error((await r.json()).detail || 'Upload failed')
      const data = await r.json()
      setSelectedDocId(data.document_id)
      await fetchDocs()
    } catch (e) { setError(e.message) } finally { setUploading(false) }
  }


  function onDrop(e) { e.preventDefault(); setDragOver(false); const f = e.dataTransfer.files[0]; if (f) handleUpload(f) }

  async function handleSend() {
    if (!input.trim() || asking) return
    const q = input.trim(); setInput('')
    const userMsg = { role: 'user', content: q }
    setMessages(prev => [...prev, userMsg])
    setAsking(true); setError('')

    // Build history from previous messages
    const history = messages.map(m => ({ role: m.role, content: m.content }))

    const endpoint = mode === 'agent' ? '/agent-query' : '/chat'
    const body = { document_id: selectedDocId, question: q, history }

    try {
      const r = await fetch(`${API}${endpoint}`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      })
      if (!r.ok) throw new Error((await r.json()).detail || 'Query failed')
      const data = await r.json()
      setMessages(prev => [...prev, {
        role: 'assistant', content: data.answer,
        confidence: data.confidence, is_fallback: data.is_fallback,
        citations: data.citations || [], tool_calls: data.tool_calls_made || [],
      }])
    } catch (e) { setError(e.message) } finally { setAsking(false) }
  }

  function handleKey(e) { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); handleSend() } }

  async function handleDeleteDoc(e, docId) {
    e.stopPropagation()
    try {
      const r = await fetch(`${API}/documents/${docId}`, { method: 'DELETE' })
      if (!r.ok) throw new Error('Failed to delete document')
      if (selectedDocId === docId) setSelectedDocId(null)
      await fetchDocs()
    } catch (err) {
      setError(err.message)
    }
  }

  const selectedDoc = documents.find(d => d.document_id === selectedDocId)

  return (
    <div className="app">
      {/* ---- Sidebar ---- */}
      <aside className="sidebar">
        <div className="sidebar-header">
          <div className="logo">Research Paper Assistant</div>
          <div className="logo-sub">RAG-powered document Q&A</div>
        </div>
        <div className="sidebar-content">
          {/* Upload */}
          <div className={`upload-area ${dragOver ? 'drag-over' : ''}`}
            onClick={() => fileRef.current?.click()}
            onDragOver={e => { e.preventDefault(); setDragOver(true) }}
            onDragLeave={() => setDragOver(false)}
            onDrop={onDrop}>
            <input ref={fileRef} type="file" accept=".pdf" onChange={e => e.target.files[0] && handleUpload(e.target.files[0])} />
            <div className="upload-icon">📄</div>
            <div className="upload-text"><strong>Upload PDF</strong><br />Click or drag & drop</div>
          </div>

          {/* Query All */}
          {documents.length > 0 && (
            <button className={`query-all-btn ${selectedDocId === null ? 'active' : ''}`}
              onClick={() => setSelectedDocId(null)}>
              🔍 Query all documents
            </button>
          )}

          {/* Doc List */}
          {documents.length > 0 && <div className="doc-list-title">Documents ({documents.length})</div>}
          {documents.map(doc => (
            <div key={doc.document_id}
              className={`doc-item ${selectedDocId === doc.document_id ? 'active' : ''}`}
              onClick={() => setSelectedDocId(doc.document_id)}>
              <span className="doc-icon">📑</span>
              <div className="doc-info">
                <div className="doc-name">{doc.filename}</div>
                <div className="doc-meta">{doc.num_pages} pages · {doc.num_chunks} chunks</div>
              </div>
              <button className="doc-delete-btn" onClick={(e) => handleDeleteDoc(e, doc.document_id)} title="Delete document">
                🗑️
              </button>
            </div>
          ))}
        </div>
      </aside>


      {/* ---- Main ---- */}
      <div className="main">
        {/* Header */}
        <div className="header">
          <div className="header-title">
            {selectedDoc ? `📑 ${selectedDoc.filename}` : documents.length > 0 ? '🔍 All Documents' : 'Upload a document to start'}
          </div>
          <div style={{ display: 'flex', gap: '0.75rem', alignItems: 'center' }}>
            {documents.length > 0 && (
              <button className="benchmark-btn" onClick={handleRunBenchmark} disabled={benchmarking}>
                {benchmarking ? '⏳ Evaluating...' : '📊 Benchmark RAG'}
              </button>
            )}
            <div className="mode-toggle">
              <button className={`mode-btn ${mode === 'simple' ? 'active' : ''}`} onClick={() => setMode('simple')}>Simple RAG</button>
              <button className={`mode-btn ${mode === 'agent' ? 'active' : ''}`} onClick={() => setMode('agent')}>⚡ Agentic</button>
            </div>
          </div>
        </div>

        {/* Chat */}
        <div className="chat-area" ref={chatRef}>
          {messages.length === 0 && (
            <div className="empty-state">
              <div className="empty-icon">🧠</div>
              <div className="empty-title">Ask anything about your documents</div>
              <div className="empty-desc">
                Upload a PDF, then ask questions. Answers are grounded in the document with page citations.
                {mode === 'agent' && ' In Agentic mode, the AI autonomously decides how to search your documents.'}
              </div>
            </div>
          )}

          {messages.map((msg, i) => (
            <div key={i} className={`message ${msg.role}`}>
              <div className="msg-avatar">{msg.role === 'user' ? '👤' : '🤖'}</div>
              <div className="msg-body">
                <div className="msg-content">{msg.content}</div>

                {msg.role === 'assistant' && msg.confidence != null && (
                  <div className="confidence-bar">
                    <ConfidenceGauge value={msg.confidence} />
                    <div className="confidence-label">
                      <strong>{Math.round(msg.confidence * 100)}%</strong> confidence
                      {msg.is_fallback && ' · fallback response'}
                    </div>
                  </div>
                )}

                {msg.tool_calls?.length > 0 && (
                  <ToolCalls calls={msg.tool_calls} />
                )}

                {msg.citations?.length > 0 && (
                  <Citations citations={msg.citations} />
                )}
              </div>
            </div>
          ))}

          {asking && (
            <div className="loading-dots">
              <span /><span /><span />
            </div>
          )}
        </div>

        {/* Input */}
        <div className="input-area">
          <div className="input-wrap">
            <textarea rows={1} placeholder={documents.length === 0 ? 'Upload a document first...' : 'Ask a question...'}
              value={input} onChange={e => setInput(e.target.value)} onKeyDown={handleKey}
              disabled={documents.length === 0 || asking} />
            <button className="send-btn" onClick={handleSend}
              disabled={!input.trim() || asking || documents.length === 0}>➤</button>
          </div>
        </div>
      </div>

      {/* Overlays */}
      {uploading && (
        <div className="uploading-overlay">
          <div className="uploading-card">
            <div className="spinner" />
            <div>Processing PDF...</div>
          </div>
        </div>
      )}
      {benchmarking && (
        <div className="uploading-overlay">
          <div className="uploading-card">
            <div className="spinner" />
            <div>Evaluating RAG System (LLM-as-a-Judge)...</div>
          </div>
        </div>
      )}
      {benchmarkData && (
        <div className="uploading-overlay" onClick={() => setBenchmarkData(null)}>
          <div className="benchmark-modal" onClick={e => e.stopPropagation()}>
            <div className="benchmark-header">
              <h3>📊 RAG Evaluation Scorecard</h3>
              <button className="close-btn" onClick={() => setBenchmarkData(null)}>✕</button>
            </div>
            <div className="benchmark-metrics">
              <div className="metric-box">
                <div className="metric-val">{(benchmarkData.mean_faithfulness * 100).toFixed(0)}%</div>
                <div className="metric-name">Faithfulness</div>
              </div>
              <div className="metric-box">
                <div className="metric-val">{(benchmarkData.mean_answer_relevance * 100).toFixed(0)}%</div>
                <div className="metric-name">Answer Relevance</div>
              </div>
              <div className="metric-box">
                <div className="metric-val">{(benchmarkData.mean_context_precision * 100).toFixed(0)}%</div>
                <div className="metric-name">Context Precision</div>
              </div>
              <div className="metric-box">
                <div className="metric-val">{benchmarkData.mean_latency_ms}ms</div>
                <div className="metric-name">Avg Latency</div>
              </div>
            </div>
            <div className="benchmark-details">
              <h4>Evaluated Queries ({benchmarkData.total_evaluations})</h4>
              {benchmarkData.results.map((res, idx) => (
                <div key={idx} className="benchmark-item">
                  <div className="bench-q">❓ {res.question}</div>
                  <div className="bench-scores">
                    Faithfulness: <strong>{(res.faithfulness * 100).toFixed(0)}%</strong> | Relevance: <strong>{(res.answer_relevance * 100).toFixed(0)}%</strong> | Latency: <strong>{res.latency_ms}ms</strong>
                  </div>
                  <div className="bench-reason">{res.reasoning}</div>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
      {error && <div className="error-toast">⚠️ {error}</div>}
    </div>
  )
}

function Citations({ citations }) {
  const [open, setOpen] = useState(false)
  return (
    <div className="citations-section">
      <button className="citations-toggle" onClick={() => setOpen(!open)}>
        {open ? '▾' : '▸'} {citations.length} source{citations.length !== 1 ? 's' : ''}
      </button>
      {open && (
        <div className="citations-list">
          {citations.map((c, i) => (
            <div key={i} className="citation-item">
              <div className="citation-header">
                <span className="citation-page">📄 {c.filename || 'Document'} — Page {c.page}</span>
                <span className="citation-score">{Math.round((c.score || 0) * 100)}%</span>
              </div>
              <div className="citation-snippet">{c.snippet}…</div>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}

function ToolCalls({ calls }) {
  const [open, setOpen] = useState(false)
  return (
    <div className="tool-calls">
      <button className="citations-toggle" onClick={() => setOpen(!open)}>
        {open ? '▾' : '▸'} ⚡ {calls.length} tool call{calls.length !== 1 ? 's' : ''}
      </button>
      {open && (
        <div className="citations-list">
          {calls.map((tc, i) => (
            <div key={i} className="tool-call-item">
              <span className="tool-name">{tc.tool}</span>
              <div className="tool-args">{JSON.stringify(tc.args)}</div>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
