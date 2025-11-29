"""LLM client wrapper for RAG systems."""

from typing import Any, Dict, List, Optional, Generator
from dataclasses import dataclass


@dataclass
class Message:
    """Chat message."""
    role: str  # "system", "user", "assistant"
    content: str


@dataclass
class LLMResponse:
    """Response from LLM."""
    content: str
    model: str
    usage: Dict[str, int] = None
    metadata: Dict[str, Any] = None


class LLMClient:
    """
    Unified LLM client supporting multiple providers.

    Supports:
    - OpenAI (GPT-4, GPT-3.5)
    - Anthropic (Claude)
    - Local models via Ollama
    - Mock responses for testing
    """

    def __init__(
        self,
        provider: str = "openai",
        model: str = "gpt-4o-mini",
        temperature: float = 0.7,
        max_tokens: int = 1024,
        api_key: Optional[str] = None
    ):
        self.provider = provider
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.api_key = api_key
        self._client = None

    def _init_client(self):
        """Lazy initialization of the LLM client."""
        if self._client is not None:
            return

        if self.provider == "openai":
            try:
                from openai import OpenAI
                self._client = OpenAI(api_key=self.api_key) if self.api_key else OpenAI()
            except ImportError:
                raise ImportError("OpenAI package required: pip install openai")

        elif self.provider == "anthropic":
            try:
                import anthropic
                self._client = anthropic.Anthropic(api_key=self.api_key) if self.api_key else anthropic.Anthropic()
            except ImportError:
                raise ImportError("Anthropic package required: pip install anthropic")

        elif self.provider == "ollama":
            try:
                import ollama
                self._client = ollama
            except ImportError:
                raise ImportError("Ollama package required: pip install ollama")

        elif self.provider == "mock":
            self._client = "mock"

        else:
            raise ValueError(f"Unknown provider: {self.provider}")

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> LLMResponse:
        """
        Generate a response from the LLM.

        Args:
            prompt: User prompt
            system_prompt: Optional system prompt
            **kwargs: Additional provider-specific parameters

        Returns:
            LLMResponse with generated content
        """
        messages = []
        if system_prompt:
            messages.append(Message(role="system", content=system_prompt))
        messages.append(Message(role="user", content=prompt))

        return self.chat(messages, **kwargs)

    def chat(
        self,
        messages: List[Message],
        **kwargs
    ) -> LLMResponse:
        """
        Chat with the LLM using message history.

        Args:
            messages: List of Message objects
            **kwargs: Additional provider-specific parameters

        Returns:
            LLMResponse with generated content
        """
        self._init_client()

        temperature = kwargs.get("temperature", self.temperature)
        max_tokens = kwargs.get("max_tokens", self.max_tokens)

        if self.provider == "openai":
            response = self._client.chat.completions.create(
                model=self.model,
                messages=[{"role": m.role, "content": m.content} for m in messages],
                temperature=temperature,
                max_tokens=max_tokens
            )
            return LLMResponse(
                content=response.choices[0].message.content,
                model=self.model,
                usage={
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens
                }
            )

        elif self.provider == "anthropic":
            # Extract system message if present
            system_msg = None
            chat_messages = []
            for m in messages:
                if m.role == "system":
                    system_msg = m.content
                else:
                    chat_messages.append({"role": m.role, "content": m.content})

            response = self._client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                system=system_msg,
                messages=chat_messages
            )
            return LLMResponse(
                content=response.content[0].text,
                model=self.model,
                usage={
                    "input_tokens": response.usage.input_tokens,
                    "output_tokens": response.usage.output_tokens
                }
            )

        elif self.provider == "ollama":
            response = self._client.chat(
                model=self.model,
                messages=[{"role": m.role, "content": m.content} for m in messages],
                options={"temperature": temperature}
            )
            return LLMResponse(
                content=response["message"]["content"],
                model=self.model
            )

        elif self.provider == "mock":
            return LLMResponse(
                content=f"[Mock response to: {messages[-1].content[:50]}...]",
                model="mock",
                usage={"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}
            )

        raise ValueError(f"Unknown provider: {self.provider}")

    def stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> Generator[str, None, None]:
        """
        Stream a response from the LLM.

        Args:
            prompt: User prompt
            system_prompt: Optional system prompt
            **kwargs: Additional parameters

        Yields:
            Response chunks as they arrive
        """
        self._init_client()

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        if self.provider == "openai":
            stream = self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=kwargs.get("temperature", self.temperature),
                max_tokens=kwargs.get("max_tokens", self.max_tokens),
                stream=True
            )
            for chunk in stream:
                if chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content

        elif self.provider == "anthropic":
            system_msg = None
            chat_messages = []
            for m in messages:
                if m["role"] == "system":
                    system_msg = m["content"]
                else:
                    chat_messages.append(m)

            with self._client.messages.stream(
                model=self.model,
                max_tokens=kwargs.get("max_tokens", self.max_tokens),
                system=system_msg,
                messages=chat_messages
            ) as stream:
                for text in stream.text_stream:
                    yield text

        elif self.provider == "mock":
            yield "[Mock streaming response]"

        else:
            raise ValueError(f"Streaming not supported for: {self.provider}")


# Convenience function for RAG prompts
def create_rag_prompt(query: str, context: List[str], instruction: Optional[str] = None) -> str:
    """
    Create a standard RAG prompt with context.

    Args:
        query: User's question
        context: List of relevant document contents
        instruction: Optional additional instruction

    Returns:
        Formatted prompt string
    """
    context_str = "\n\n---\n\n".join(context)

    prompt = f"""Based on the following context, please answer the question.

Context:
{context_str}

Question: {query}
"""

    if instruction:
        prompt += f"\n{instruction}\n"

    prompt += "\nAnswer:"
    return prompt
