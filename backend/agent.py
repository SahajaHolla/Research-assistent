"""
Agentic RAG: an autonomous LLM agent that decides when and how to search
documents using Gemini function calling, rather than always retrieving blindly.
"""
from typing import Dict, List, Optional
from google import genai
from google.genai import types

from config import settings
from ingest import extract_pages
from rag import VectorStore, rerank, _normalize_confidence

AGENT_SYSTEM_PROMPT = """You are an intelligent research assistant agent. You have access to tools
that let you search uploaded documents.

Rules:
1. Use the search tools (search_document or search_all_documents) to find relevant information.
2. If the user targets a specific document, use search_document with that document's ID.
3. Once a tool returns search results, read the results and output your final answer directly.
4. Do NOT call the search tool again if the search results already contain the needed information.
5. Base your answer ONLY on the search results. Cite the source document and page number for facts.
6. If you cannot find relevant information after searching, state clearly that the document does not contain it.
"""

TOOL_DECLARATIONS = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="search_document",
            description="Search a specific uploaded document for information relevant to a query. Returns matching excerpts with page numbers.",
            parameters=types.Schema(
                type="OBJECT",
                properties={
                    "query": types.Schema(type="STRING", description="The search query to find relevant content"),
                    "document_id": types.Schema(type="STRING", description="The ID of the document to search"),
                },
                required=["query", "document_id"],
            ),
        ),
        types.FunctionDeclaration(
            name="search_all_documents",
            description="Search across ALL uploaded documents for information relevant to a query. Use when no specific document is targeted.",
            parameters=types.Schema(
                type="OBJECT",
                properties={
                    "query": types.Schema(type="STRING", description="The search query to find relevant content"),
                },
                required=["query"],
            ),
        ),
        types.FunctionDeclaration(
            name="list_documents",
            description="List all uploaded documents with their IDs, filenames, and page counts.",
            parameters=types.Schema(
                type="OBJECT",
                properties={},
            ),
        ),
    ]
)



class AgentRunner:
    """Runs an agentic RAG loop using Gemini function calling."""

    def __init__(self, stores: Dict[str, VectorStore], doc_meta: dict):
        self.stores = stores
        self.doc_meta = doc_meta
        self.tool_calls_log: List[dict] = []

    def _execute_tool(self, name: str, args: dict) -> str:
        """Execute a tool and return the result as a string."""
        if name == "search_document":
            return self._search_document(args.get("query", ""), args.get("document_id", ""))
        elif name == "search_all_documents":
            return self._search_all(args.get("query", ""))
        elif name == "list_documents":
            return self._list_documents()
        return f"Unknown tool: {name}"

    def _search_document(self, query: str, document_id: str) -> str:
        store = self.stores.get(document_id)
        if not store:
            return f"Document '{document_id}' not found. Use list_documents to see available documents."
        results = store.search(query, top_k=settings.retrieval_top_k)
        try:
            results = rerank(query, results, top_k=settings.top_k)
        except Exception:
            results = results[:settings.top_k]
        if not results:
            return "No relevant results found."
        meta = self.doc_meta.get(document_id)
        fname = meta.filename if meta else document_id
        lines = []
        for chunk, score in results:
            lines.append(f"[{fname} — Page {chunk.page} (score: {score:.2f})]\n{chunk.text[:300]}")
        return "\n\n".join(lines)

    def _search_all(self, query: str) -> str:
        all_results = []
        for doc_id, store in self.stores.items():
            results = store.search(query, top_k=settings.top_k)
            all_results.extend(results)
        # Sort by score descending and take top
        all_results.sort(key=lambda x: x[1], reverse=True)
        all_results = all_results[:settings.retrieval_top_k]
        try:
            all_results = rerank(query, all_results, top_k=settings.top_k)
        except Exception:
            all_results = all_results[:settings.top_k]
        if not all_results:
            return "No relevant results found across any documents."
        lines = []
        for chunk, score in all_results:
            fname = chunk.filename or chunk.document_id
            lines.append(f"[{fname} — Page {chunk.page} (score: {score:.2f})]\n{chunk.text[:300]}")
        return "\n\n".join(lines)

    def _list_documents(self) -> str:
        if not self.doc_meta:
            return "No documents uploaded yet."
        lines = []
        for doc_id, meta in self.doc_meta.items():
            lines.append(f"- ID: {doc_id}, File: {meta.filename}, Pages: {meta.num_pages}, Chunks: {meta.num_chunks}")
        return "\n".join(lines)

    def run(self, question: str, document_id: str = None, history: list = None) -> dict:
        """Run the agent loop. Returns dict with answer, confidence, citations, tool_calls_made."""
        self.tool_calls_log = []
        client = genai.Client(api_key=settings.gemini_api_key)

        # Build initial contents
        contents = []
        if history:
            for msg in history:
                role = msg.get("role", getattr(msg, "role", "user"))
                content = msg.get("content", getattr(msg, "content", ""))
                contents.append(types.Content(
                    role=role,
                    parts=[types.Part.from_text(text=content)]
                ))

        # Build user prompt
        user_text = question
        if document_id:
            user_text = f"User Question: {question}\n(Note: Document '{document_id}' is selected. Search this document for relevant context.)"

        contents.append(types.Content(
            role="user",
            parts=[types.Part.from_text(text=user_text)]
        ))

        answer = ""
        # Agent loop (up to 8 iterations)
        for _iteration in range(8):
            response = client.models.generate_content(
                model=settings.gemini_model,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=AGENT_SYSTEM_PROMPT,
                    tools=[TOOL_DECLARATIONS],
                    max_output_tokens=800,
                ),
            )

            if not response.candidates:
                answer = "Could not obtain response from LLM."
                break

            candidate = response.candidates[0]
            parts = candidate.content.parts if candidate.content else []

            # Extract text if available
            text_parts = [p.text for p in parts if p.text]
            if text_parts:
                answer = "\n".join(text_parts)

            # Check if model wants to call functions
            function_calls = [p for p in parts if p.function_call]
            if not function_calls:
                break
            
            # Add model response
            contents.append(candidate.content)

            # Execute function calls and send results back
            function_response_parts = []
            for part in function_calls:
                fc = part.function_call
                tool_name = fc.name
                tool_args = dict(fc.args) if fc.args else {}

                result = self._execute_tool(tool_name, tool_args)
                self.tool_calls_log.append({
                    "tool": tool_name,
                    "args": tool_args,
                    "result": result[:500],
                })

                function_response_parts.append(
                    types.Part.from_function_response(
                        name=tool_name,
                        response={"result": result},
                    )
                )

            contents.append(types.Content(
                role="user",
                parts=function_response_parts
            ))

        if not answer:
            if self.tool_calls_log:
                results_text = "\n\n".join(t["result"] for t in self.tool_calls_log)
                answer = f"Based on retrieved search results:\n\n{results_text}"
            else:
                answer = "I could not find information on that topic in the uploaded document."

        return {
            "answer": answer,
            "confidence": 0.85,
            "is_fallback": False,
            "citations": [],
            "tool_calls_made": self.tool_calls_log,
        }

