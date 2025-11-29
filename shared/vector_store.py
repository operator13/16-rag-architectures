"""Vector storage implementations for RAG systems."""

import json
import os
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, field
import numpy as np

from .base_rag import Document


@dataclass
class VectorEntry:
    """Entry in the vector store."""
    id: str
    embedding: List[float]
    document: Document
    metadata: Dict[str, Any] = field(default_factory=dict)


class VectorStore:
    """
    In-memory vector store with persistence support.

    For production, consider using:
    - Pinecone
    - Weaviate
    - Milvus
    - Qdrant
    - ChromaDB
    """

    def __init__(self, dimension: int = 1536, persist_path: Optional[str] = None):
        self.dimension = dimension
        self.persist_path = persist_path
        self.entries: Dict[str, VectorEntry] = {}
        self._id_counter = 0

        if persist_path and os.path.exists(persist_path):
            self.load()

    def add(
        self,
        embeddings: List[List[float]],
        documents: List[Document],
        ids: Optional[List[str]] = None
    ) -> List[str]:
        """
        Add documents with their embeddings to the store.

        Args:
            embeddings: List of embedding vectors
            documents: List of Document objects
            ids: Optional list of IDs (auto-generated if not provided)

        Returns:
            List of assigned IDs
        """
        if ids is None:
            ids = [self._generate_id() for _ in embeddings]

        for id_, embedding, doc in zip(ids, embeddings, documents):
            self.entries[id_] = VectorEntry(
                id=id_,
                embedding=embedding,
                document=doc,
                metadata=doc.metadata
            )
            doc.id = id_
            doc.embedding = embedding

        if self.persist_path:
            self.save()

        return ids

    def search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        filter_metadata: Optional[Dict[str, Any]] = None
    ) -> List[Tuple[Document, float]]:
        """
        Search for similar documents.

        Args:
            query_embedding: Query vector
            top_k: Number of results to return
            filter_metadata: Optional metadata filters

        Returns:
            List of (Document, score) tuples sorted by similarity
        """
        if not self.entries:
            return []

        results = []
        query_vec = np.array(query_embedding)

        for entry in self.entries.values():
            # Apply metadata filter
            if filter_metadata:
                if not self._matches_filter(entry.metadata, filter_metadata):
                    continue

            # Calculate cosine similarity
            doc_vec = np.array(entry.embedding)
            similarity = float(
                np.dot(query_vec, doc_vec) /
                (np.linalg.norm(query_vec) * np.linalg.norm(doc_vec))
            )
            results.append((entry.document, similarity))

        # Sort by similarity (descending)
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]

    def delete(self, ids: List[str]) -> int:
        """Delete documents by ID. Returns number deleted."""
        deleted = 0
        for id_ in ids:
            if id_ in self.entries:
                del self.entries[id_]
                deleted += 1

        if self.persist_path and deleted > 0:
            self.save()

        return deleted

    def get(self, id_: str) -> Optional[Document]:
        """Get a document by ID."""
        entry = self.entries.get(id_)
        return entry.document if entry else None

    def clear(self):
        """Clear all entries."""
        self.entries.clear()
        self._id_counter = 0

        if self.persist_path:
            self.save()

    def save(self):
        """Persist the vector store to disk."""
        if not self.persist_path:
            return

        data = {
            "dimension": self.dimension,
            "id_counter": self._id_counter,
            "entries": [
                {
                    "id": e.id,
                    "embedding": e.embedding,
                    "content": e.document.content,
                    "metadata": e.document.metadata
                }
                for e in self.entries.values()
            ]
        }

        with open(self.persist_path, "w") as f:
            json.dump(data, f)

    def load(self):
        """Load the vector store from disk."""
        if not self.persist_path or not os.path.exists(self.persist_path):
            return

        with open(self.persist_path, "r") as f:
            data = json.load(f)

        self.dimension = data["dimension"]
        self._id_counter = data["id_counter"]

        for entry_data in data["entries"]:
            doc = Document(
                content=entry_data["content"],
                metadata=entry_data["metadata"],
                embedding=entry_data["embedding"],
                id=entry_data["id"]
            )
            self.entries[entry_data["id"]] = VectorEntry(
                id=entry_data["id"],
                embedding=entry_data["embedding"],
                document=doc,
                metadata=entry_data["metadata"]
            )

    def _generate_id(self) -> str:
        """Generate a unique ID."""
        self._id_counter += 1
        return f"doc_{self._id_counter}"

    def _matches_filter(
        self,
        metadata: Dict[str, Any],
        filter_: Dict[str, Any]
    ) -> bool:
        """Check if metadata matches filter criteria."""
        for key, value in filter_.items():
            if key not in metadata:
                return False
            if metadata[key] != value:
                return False
        return True

    def __len__(self) -> int:
        return len(self.entries)

    def __repr__(self) -> str:
        return f"VectorStore(dimension={self.dimension}, entries={len(self)})"


class ChromaVectorStore:
    """
    ChromaDB-backed vector store for production use.
    """

    def __init__(
        self,
        collection_name: str = "default",
        persist_directory: Optional[str] = None
    ):
        try:
            import chromadb
        except ImportError:
            raise ImportError("ChromaDB required: pip install chromadb")

        if persist_directory:
            self.client = chromadb.PersistentClient(path=persist_directory)
        else:
            self.client = chromadb.Client()

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

    def add(
        self,
        embeddings: List[List[float]],
        documents: List[Document],
        ids: Optional[List[str]] = None
    ) -> List[str]:
        """Add documents to ChromaDB."""
        if ids is None:
            ids = [f"doc_{i}" for i in range(len(documents))]

        self.collection.add(
            embeddings=embeddings,
            documents=[d.content for d in documents],
            metadatas=[d.metadata for d in documents],
            ids=ids
        )
        return ids

    def search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        filter_metadata: Optional[Dict[str, Any]] = None
    ) -> List[Tuple[Document, float]]:
        """Search ChromaDB for similar documents."""
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=filter_metadata
        )

        documents = []
        for i, (doc_content, metadata, distance) in enumerate(zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0]
        )):
            doc = Document(content=doc_content, metadata=metadata)
            # Convert distance to similarity (ChromaDB returns L2 distance by default)
            similarity = 1 / (1 + distance)
            documents.append((doc, similarity))

        return documents
