"""
Multi-Modal RAG Implementation

Processes text, images, and audio together - perfect for video
summarization, captioning, and multi-modal AI tools.

Architecture:
1. Multi-modal encoders (text, image, audio)
2. Cross-modal alignment
3. Unified retrieval space
4. Multi-modal generation
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import base64
from typing import Any, Dict, List, Optional, Union
from dataclasses import dataclass, field
from enum import Enum
from shared.base_rag import BaseRAG, Document, RetrievalResult, GenerationResult
from shared.embeddings import EmbeddingModel
from shared.vector_store import VectorStore
from shared.llm_client import LLMClient


class ModalityType(Enum):
    """Supported modality types."""
    TEXT = "text"
    IMAGE = "image"
    AUDIO = "audio"
    VIDEO = "video"


@dataclass
class MultiModalContent:
    """Content that can be text, image, audio, or video."""
    modality: ModalityType
    content: Union[str, bytes]  # Text string or binary data
    metadata: Dict[str, Any] = field(default_factory=dict)
    description: str = ""  # Text description for non-text modalities
    embedding: List[float] = None


@dataclass
class MultiModalDocument(Document):
    """Document with multiple modalities."""
    modalities: List[MultiModalContent] = field(default_factory=list)


class ImageEncoder:
    """Encodes images into embeddings."""

    def __init__(self, model_name: str = "clip", use_mock: bool = False):
        self.model_name = model_name
        self.use_mock = use_mock
        self._model = None

    def _init_model(self):
        if self._model or self.use_mock:
            return

        if self.model_name == "clip":
            try:
                import torch
                from transformers import CLIPProcessor, CLIPModel
                self._model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
                self._processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
            except ImportError:
                self.use_mock = True

    def encode(self, image_data: bytes) -> List[float]:
        """Encode image to embedding vector."""
        self._init_model()

        if self.use_mock:
            # Mock: return deterministic embedding
            import hashlib
            import numpy as np
            hash_val = int(hashlib.md5(image_data[:100] if isinstance(image_data, bytes) else image_data.encode()[:100]).hexdigest(), 16)
            np.random.seed(hash_val % (2**32))
            return np.random.randn(512).tolist()

        # Real CLIP encoding
        from PIL import Image
        import io
        import torch

        image = Image.open(io.BytesIO(image_data))
        inputs = self._processor(images=image, return_tensors="pt")

        with torch.no_grad():
            outputs = self._model.get_image_features(**inputs)

        return outputs[0].numpy().tolist()

    def encode_text_for_image(self, text: str) -> List[float]:
        """Encode text query for image search."""
        self._init_model()

        if self.use_mock:
            import hashlib
            import numpy as np
            hash_val = int(hashlib.md5(text.encode()).hexdigest(), 16)
            np.random.seed(hash_val % (2**32))
            return np.random.randn(512).tolist()

        import torch
        inputs = self._processor(text=[text], return_tensors="pt", padding=True)

        with torch.no_grad():
            outputs = self._model.get_text_features(**inputs)

        return outputs[0].numpy().tolist()


class AudioEncoder:
    """Encodes audio into embeddings."""

    def __init__(self, model_name: str = "whisper", use_mock: bool = False):
        self.model_name = model_name
        self.use_mock = use_mock

    def encode(self, audio_data: bytes) -> List[float]:
        """Encode audio to embedding vector."""
        if self.use_mock:
            import hashlib
            import numpy as np
            hash_val = int(hashlib.md5(audio_data[:100] if isinstance(audio_data, bytes) else audio_data.encode()[:100]).hexdigest(), 16)
            np.random.seed(hash_val % (2**32))
            return np.random.randn(512).tolist()

        # Real implementation would use Whisper or similar
        raise NotImplementedError("Real audio encoding requires additional setup")

    def transcribe(self, audio_data: bytes) -> str:
        """Transcribe audio to text."""
        if self.use_mock:
            return "[Transcribed audio content]"

        # Real implementation would use Whisper
        raise NotImplementedError("Real transcription requires additional setup")


class MultiModalRAG(BaseRAG):
    """
    Multi-Modal RAG for text, images, and audio.

    Features:
    - Unified embedding space for all modalities
    - Cross-modal search (text to image, etc.)
    - Multi-modal context in generation
    - Vision-language model integration

    Use cases:
    - Image search with text queries
    - Video content analysis
    - Multi-modal document understanding
    - Visual question answering
    """

    def __init__(
        self,
        text_model: str = "text-embedding-3-small",
        image_model: str = "clip",
        llm_model: str = "gpt-4o-mini",
        llm_provider: str = "openai",
        use_mock: bool = False
    ):
        super().__init__(
            name="Multi-Modal RAG",
            description="Process text, images, and audio together"
        )

        backend = "mock" if use_mock else "openai"
        provider = "mock" if use_mock else llm_provider

        self.text_embedder = EmbeddingModel(model_name=text_model, backend=backend)
        self.image_encoder = ImageEncoder(model_name=image_model, use_mock=use_mock)
        self.audio_encoder = AudioEncoder(use_mock=use_mock)
        self.llm = LLMClient(provider=provider, model=llm_model)
        self.use_mock = use_mock

        # Separate stores for each modality
        self.text_store = VectorStore(dimension=self.text_embedder.dimension)
        self.image_store = VectorStore(dimension=512)  # CLIP dimension
        self.audio_store = VectorStore(dimension=512)

        self.multi_modal_docs: List[MultiModalDocument] = []

    def _get_store_for_modality(self, modality: ModalityType) -> VectorStore:
        """Get the appropriate vector store for a modality."""
        stores = {
            ModalityType.TEXT: self.text_store,
            ModalityType.IMAGE: self.image_store,
            ModalityType.AUDIO: self.audio_store,
            ModalityType.VIDEO: self.image_store  # Videos use image store (keyframes)
        }
        return stores.get(modality, self.text_store)

    def ingest_multimodal(
        self,
        contents: List[MultiModalContent],
        metadata: Optional[Dict] = None
    ) -> None:
        """
        Ingest multi-modal content.

        Args:
            contents: List of MultiModalContent objects
            metadata: Optional shared metadata
        """
        for content in contents:
            if content.modality == ModalityType.TEXT:
                embedding = self.text_embedder.embed(content.content)
                store = self.text_store
            elif content.modality == ModalityType.IMAGE:
                embedding = self.image_encoder.encode(content.content)
                store = self.image_store
            elif content.modality == ModalityType.AUDIO:
                embedding = self.audio_encoder.encode(content.content)
                # Also transcribe and store text
                transcript = self.audio_encoder.transcribe(content.content)
                content.description = transcript
                store = self.audio_store
            else:
                continue

            content.embedding = embedding
            doc = Document(
                content=content.description or str(content.content)[:200],
                metadata={
                    **(metadata or {}),
                    "modality": content.modality.value,
                    **content.metadata
                }
            )
            store.add([embedding], [doc])

    def ingest(
        self,
        documents: List[str],
        metadata: Optional[List[Dict]] = None
    ) -> None:
        """Ingest text documents."""
        if metadata is None:
            metadata = [{} for _ in documents]

        contents = [
            MultiModalContent(
                modality=ModalityType.TEXT,
                content=doc,
                metadata=meta
            )
            for doc, meta in zip(documents, metadata)
        ]

        self.ingest_multimodal(contents)
        self.documents.extend([
            Document(content=doc, metadata=meta)
            for doc, meta in zip(documents, metadata)
        ])

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        modalities: Optional[List[ModalityType]] = None
    ) -> RetrievalResult:
        """
        Retrieve from specified modalities.

        Args:
            query: Text query
            top_k: Results per modality
            modalities: Which modalities to search (default: all)
        """
        if modalities is None:
            modalities = [ModalityType.TEXT, ModalityType.IMAGE, ModalityType.AUDIO]

        all_results = []

        for modality in modalities:
            if modality == ModalityType.TEXT:
                query_embedding = self.text_embedder.embed(query)
            elif modality == ModalityType.IMAGE:
                query_embedding = self.image_encoder.encode_text_for_image(query)
            elif modality == ModalityType.AUDIO:
                query_embedding = self.text_embedder.embed(query)  # Text search for audio
            else:
                continue

            store = self._get_store_for_modality(modality)
            results = store.search(query_embedding, top_k)

            for doc, score in results:
                doc.metadata["modality"] = modality.value
                all_results.append((doc, score, modality))

        # Sort by score
        all_results.sort(key=lambda x: x[1], reverse=True)

        documents = [doc for doc, _, _ in all_results[:top_k * 2]]
        scores = [score for _, score, _ in all_results[:top_k * 2]]

        return RetrievalResult(
            documents=documents,
            scores=scores,
            metadata={"modalities_searched": [m.value for m in modalities]}
        )

    def generate(self, query: str, context: List[Document]) -> GenerationResult:
        """Generate response using multi-modal context."""
        # Group context by modality
        text_context = []
        image_context = []
        audio_context = []

        for doc in context:
            modality = doc.metadata.get("modality", "text")
            if modality == "text":
                text_context.append(doc.content)
            elif modality == "image":
                image_context.append(f"[Image: {doc.content}]")
            elif modality == "audio":
                audio_context.append(f"[Audio transcript: {doc.content}]")

        # Build prompt
        prompt_parts = ["Based on the following multi-modal context:"]

        if text_context:
            prompt_parts.append("\nText documents:")
            prompt_parts.extend(f"- {t[:200]}" for t in text_context)

        if image_context:
            prompt_parts.append("\nImage descriptions:")
            prompt_parts.extend(f"- {i}" for i in image_context)

        if audio_context:
            prompt_parts.append("\nAudio transcripts:")
            prompt_parts.extend(f"- {a}" for a in audio_context)

        prompt_parts.append(f"\nQuestion: {query}")
        prompt_parts.append("\nProvide a comprehensive answer using all available modalities.")

        prompt = "\n".join(prompt_parts)

        system_prompt = """You are a multi-modal AI assistant that can understand
and reason across text, images, and audio content. Synthesize information
from all modalities to provide comprehensive answers."""

        response = self.llm.generate(prompt, system_prompt=system_prompt)

        return GenerationResult(
            response=response.content,
            sources=context,
            metadata={"modalities_in_context": {
                "text": len(text_context),
                "image": len(image_context),
                "audio": len(audio_context)
            }}
        )


# Example usage
if __name__ == "__main__":
    rag = MultiModalRAG(use_mock=True)

    # Ingest text documents
    text_docs = [
        "The Eiffel Tower is a wrought-iron lattice tower in Paris, France.",
        "Mount Fuji is an active stratovolcano and the highest peak in Japan.",
        "The Great Barrier Reef is the world's largest coral reef system."
    ]
    rag.ingest(text_docs)

    # Ingest mock images (descriptions for demo)
    image_contents = [
        MultiModalContent(
            modality=ModalityType.IMAGE,
            content=b"mock_image_data_eiffel",
            description="Photo of the Eiffel Tower at sunset",
            metadata={"location": "Paris"}
        ),
        MultiModalContent(
            modality=ModalityType.IMAGE,
            content=b"mock_image_data_fuji",
            description="Snow-capped Mount Fuji with cherry blossoms",
            metadata={"location": "Japan"}
        )
    ]
    rag.ingest_multimodal(image_contents)

    # Query across modalities
    question = "Tell me about famous landmarks"
    print(f"\nQuestion: {question}\n")

    result = rag.query(question)
    print(f"Answer: {result.response}\n")
    print(f"Modalities used: {result.metadata.get('modalities_in_context', {})}")
