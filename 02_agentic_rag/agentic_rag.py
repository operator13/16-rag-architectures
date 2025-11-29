"""
Agentic RAG Implementation

Empowers AI agents to retrieve and act autonomously, perfect for
assistants that need dynamic, tool-based reasoning.

Architecture:
1. Agent with tool definitions
2. Dynamic tool selection
3. Iterative retrieval and reasoning
4. Action execution
5. Result synthesis
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import json
from typing import Any, Callable, Dict, List, Optional
from dataclasses import dataclass, field
from shared.base_rag import BaseRAG, Document, RetrievalResult, GenerationResult
from shared.embeddings import EmbeddingModel
from shared.vector_store import VectorStore
from shared.llm_client import LLMClient


@dataclass
class Tool:
    """Represents a tool the agent can use."""
    name: str
    description: str
    parameters: Dict[str, Any]
    function: Callable


@dataclass
class AgentAction:
    """An action taken by the agent."""
    tool: str
    parameters: Dict[str, Any]
    result: Any = None
    reasoning: str = ""


@dataclass
class AgentState:
    """Current state of the agent."""
    query: str
    actions: List[AgentAction] = field(default_factory=list)
    context: List[Document] = field(default_factory=list)
    final_answer: str = None
    iteration: int = 0
    max_iterations: int = 5


class AgenticRAG(BaseRAG):
    """
    Agentic RAG implementation with tool-based reasoning.

    Features:
    - Dynamic tool selection based on query
    - Multi-step reasoning chains
    - Autonomous decision making
    - Tool execution and result synthesis

    Use cases:
    - Complex research tasks
    - Multi-source information gathering
    - Task automation with knowledge retrieval
    """

    def __init__(
        self,
        embedding_model: str = "text-embedding-3-small",
        llm_model: str = "gpt-4o-mini",
        llm_provider: str = "openai",
        max_iterations: int = 5,
        use_mock: bool = False
    ):
        super().__init__(
            name="Agentic RAG",
            description="Autonomous retrieval with tool-based reasoning"
        )

        backend = "mock" if use_mock else "openai"
        provider = "mock" if use_mock else llm_provider

        self.embedder = EmbeddingModel(model_name=embedding_model, backend=backend)
        self.vector_store = VectorStore(dimension=self.embedder.dimension)
        self.llm = LLMClient(provider=provider, model=llm_model)
        self.max_iterations = max_iterations
        self.tools: Dict[str, Tool] = {}
        self.use_mock = use_mock

        # Register default tools
        self._register_default_tools()

    def _register_default_tools(self):
        """Register built-in tools."""
        self.register_tool(
            name="search_knowledge_base",
            description="Search the knowledge base for relevant information",
            parameters={"query": "string", "top_k": "integer (default 5)"},
            function=self._tool_search
        )

        self.register_tool(
            name="get_document_details",
            description="Get full details of a specific document by ID",
            parameters={"document_id": "string"},
            function=self._tool_get_document
        )

        self.register_tool(
            name="summarize",
            description="Summarize a piece of text",
            parameters={"text": "string"},
            function=self._tool_summarize
        )

        self.register_tool(
            name="compare",
            description="Compare multiple pieces of information",
            parameters={"items": "list of strings"},
            function=self._tool_compare
        )

    def register_tool(
        self,
        name: str,
        description: str,
        parameters: Dict[str, Any],
        function: Callable
    ):
        """Register a new tool for the agent."""
        self.tools[name] = Tool(
            name=name,
            description=description,
            parameters=parameters,
            function=function
        )

    def _tool_search(self, query: str, top_k: int = 5) -> List[Dict]:
        """Search knowledge base tool."""
        result = self.retrieve(query, top_k)
        return [
            {"id": doc.id, "content": doc.content[:200], "score": score}
            for doc, score in zip(result.documents, result.scores)
        ]

    def _tool_get_document(self, document_id: str) -> Optional[Dict]:
        """Get document details tool."""
        doc = self.vector_store.get(document_id)
        if doc:
            return {"id": doc.id, "content": doc.content, "metadata": doc.metadata}
        return None

    def _tool_summarize(self, text: str) -> str:
        """Summarize text tool."""
        if self.use_mock:
            return f"[Summary of: {text[:50]}...]"

        response = self.llm.generate(
            f"Summarize this text concisely:\n\n{text}",
            system_prompt="You are a concise summarizer."
        )
        return response.content

    def _tool_compare(self, items: List[str]) -> str:
        """Compare items tool."""
        if self.use_mock:
            return f"[Comparison of {len(items)} items]"

        items_text = "\n".join(f"- Item {i+1}: {item}" for i, item in enumerate(items))
        response = self.llm.generate(
            f"Compare these items:\n\n{items_text}",
            system_prompt="You compare and contrast information objectively."
        )
        return response.content

    def _get_tools_description(self) -> str:
        """Generate tools description for the agent prompt."""
        tools_desc = []
        for tool in self.tools.values():
            params = json.dumps(tool.parameters, indent=2)
            tools_desc.append(f"- {tool.name}: {tool.description}\n  Parameters: {params}")
        return "\n".join(tools_desc)

    def _parse_agent_response(self, response: str) -> Optional[AgentAction]:
        """Parse agent response to extract tool call."""
        # Look for JSON tool call in response
        try:
            # Find JSON block
            start = response.find("{")
            end = response.rfind("}") + 1
            if start >= 0 and end > start:
                json_str = response[start:end]
                data = json.loads(json_str)

                if "tool" in data:
                    return AgentAction(
                        tool=data["tool"],
                        parameters=data.get("parameters", {}),
                        reasoning=data.get("reasoning", "")
                    )
        except json.JSONDecodeError:
            pass

        # Check for FINAL_ANSWER marker
        if "FINAL_ANSWER:" in response:
            return None

        return None

    def _execute_tool(self, action: AgentAction) -> Any:
        """Execute a tool and return result."""
        if action.tool not in self.tools:
            return f"Error: Unknown tool '{action.tool}'"

        tool = self.tools[action.tool]
        try:
            result = tool.function(**action.parameters)
            action.result = result
            return result
        except Exception as e:
            return f"Error executing tool: {str(e)}"

    def ingest(
        self,
        documents: List[str],
        metadata: Optional[List[Dict]] = None
    ) -> None:
        """Ingest documents into the knowledge base."""
        if metadata is None:
            metadata = [{} for _ in documents]

        embeddings = self.embedder.embed_batch(documents)
        docs = [
            Document(content=doc, metadata=meta)
            for doc, meta in zip(documents, metadata)
        ]
        self.vector_store.add(embeddings, docs)
        self.documents.extend(docs)

    def retrieve(self, query: str, top_k: int = 5) -> RetrievalResult:
        """Retrieve relevant documents."""
        query_embedding = self.embedder.embed(query)
        results = self.vector_store.search(query_embedding, top_k)

        return RetrievalResult(
            documents=[doc for doc, _ in results],
            scores=[score for _, score in results]
        )

    def generate(self, query: str, context: List[Document]) -> GenerationResult:
        """Generate response using agent reasoning."""
        state = AgentState(query=query, context=context, max_iterations=self.max_iterations)

        while state.iteration < state.max_iterations:
            state.iteration += 1

            # Build agent prompt
            prompt = self._build_agent_prompt(state)

            if self.use_mock:
                # Mock: just return a final answer
                state.final_answer = f"[Agent answer for: {query}]"
                break

            response = self.llm.generate(
                prompt,
                system_prompt=self._get_system_prompt()
            )

            # Parse response
            action = self._parse_agent_response(response.content)

            if action is None:
                # Extract final answer
                if "FINAL_ANSWER:" in response.content:
                    state.final_answer = response.content.split("FINAL_ANSWER:")[1].strip()
                else:
                    state.final_answer = response.content
                break

            # Execute tool
            result = self._execute_tool(action)
            state.actions.append(action)

            # Add retrieved docs to context
            if action.tool == "search_knowledge_base" and isinstance(result, list):
                for item in result:
                    if "content" in item:
                        state.context.append(Document(content=item["content"]))

        return GenerationResult(
            response=state.final_answer or "Unable to generate answer",
            sources=state.context,
            metadata={
                "iterations": state.iteration,
                "actions": [
                    {"tool": a.tool, "params": a.parameters}
                    for a in state.actions
                ]
            }
        )

    def _get_system_prompt(self) -> str:
        return f"""You are an AI agent with access to tools. Your goal is to answer
questions by using the available tools strategically.

Available tools:
{self._get_tools_description()}

To use a tool, respond with JSON:
{{"tool": "tool_name", "parameters": {{}}, "reasoning": "why using this tool"}}

When you have enough information, respond with:
FINAL_ANSWER: Your comprehensive answer here

Always think step-by-step and use tools when needed."""

    def _build_agent_prompt(self, state: AgentState) -> str:
        prompt_parts = [f"Question: {state.query}"]

        if state.context:
            context_str = "\n".join(f"- {doc.content[:200]}" for doc in state.context[:5])
            prompt_parts.append(f"\nRelevant context:\n{context_str}")

        if state.actions:
            actions_str = "\n".join(
                f"Step {i+1}: Used {a.tool} -> {str(a.result)[:200]}"
                for i, a in enumerate(state.actions)
            )
            prompt_parts.append(f"\nPrevious actions:\n{actions_str}")

        prompt_parts.append(f"\nIteration {state.iteration}/{state.max_iterations}")
        prompt_parts.append("\nWhat would you like to do next?")

        return "\n".join(prompt_parts)


# Example usage
if __name__ == "__main__":
    rag = AgenticRAG(use_mock=True)

    # Sample documents
    documents = [
        "Python is a high-level programming language known for its simplicity and readability.",
        "JavaScript is the language of the web, running in browsers and on servers with Node.js.",
        "Rust provides memory safety without garbage collection, ideal for systems programming.",
        "Go (Golang) is designed by Google for simplicity, concurrency, and performance."
    ]

    rag.ingest(documents, metadata=[
        {"topic": "Python"},
        {"topic": "JavaScript"},
        {"topic": "Rust"},
        {"topic": "Go"}
    ])

    # Query with agent reasoning
    question = "Compare Python and Rust for building web applications"
    print(f"\nQuestion: {question}\n")

    result = rag.query(question)
    print(f"Answer: {result.response}\n")
    print(f"Agent took {result.metadata['iterations']} iterations")
    print(f"Actions: {result.metadata['actions']}")
