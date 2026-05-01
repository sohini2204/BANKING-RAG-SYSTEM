"""
Vector Store using FAISS + Sentence Transformers
Industry-standard RAG implementation
"""

import numpy as np
import faiss
import pickle
from typing import List, Dict
from pathlib import Path
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import normalize


class BankingVectorStore:
    """
    Enterprise-grade vector store using FAISS and Sentence Transformers
    
    WHY SENTENCE TRANSFORMERS:
    - Semantic understanding (not just keywords)
    - Handles synonyms: "home loan" ≈ "housing mortgage"
    - 384-dimensional embeddings (all-MiniLM-L6-v2)
    - Fast inference (~10ms per query)
    
    WHY FAISS:
    - Facebook's optimized similarity search
    - 100x faster than brute force
    - Supports cosine similarity via inner product
    - Scales to millions of vectors
    """
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        # Load sentence transformer model
        print(f"🔄 Loading Sentence Transformer: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.embedding_dim = 384  # For all-MiniLM-L6-v2
        
        # FAISS index for inner product (cosine similarity after normalization)
        self.index = None
        self.chunks = []
        self.metadata = []
        
        print(f"✅ Model loaded. Embedding dimension: {self.embedding_dim}")
    
    def add_documents(self, chunks: List[str], metadata: List[Dict]):
        """Add documents to vector store with FAISS index"""
        
        print(f"🔄 Generating embeddings for {len(chunks)} chunks...")
        
        # Generate embeddings using Sentence Transformer
        embeddings = self.model.encode(
            chunks,
            normalize_embeddings=True,  # For cosine similarity
            show_progress_bar=True,
            batch_size=32
        )
        
        # Create FAISS index (IndexFlatIP = Inner Product = Cosine for normalized vectors)
        self.index = faiss.IndexFlatIP(self.embedding_dim)
        self.index.add(embeddings.astype('float32'))
        
        # Store chunks and metadata
        self.chunks = chunks
        self.metadata = metadata
        
        print(f"✅ FAISS index created with {self.index.ntotal} vectors")
        print(f"✅ Index type: {type(self.index).__name__}")
    
    def search(self, query: str, k: int = 5) -> List[Dict]:
        """
        Search for similar chunks using FAISS
        
        WHY TOP-K=5:
        - 3 too few (may miss context)
        - 7 too many (LLM gets distracted)
        - 5 optimal for banking queries
        """
        
        if self.index is None or self.index.ntotal == 0:
            return []
        
        # Generate query embedding
        query_embedding = self.model.encode(
            [query],
            normalize_embeddings=True
        ).astype('float32')
        
        # Search FAISS index
        distances, indices = self.index.search(query_embedding, k)
        
        # Format results
        results = []
        for idx, score in zip(indices[0], distances[0]):
            if idx != -1 and idx < len(self.chunks):
                results.append({
                    'content': self.chunks[idx],
                    'similarity_score': float(score),  # Cosine similarity (0-1)
                    'metadata': self.metadata[idx],
                    'chunk_id': int(idx)
                })
        
        return results
    
    def save(self, path: str = "data/embeddings"):
        """Save FAISS index and data to disk"""
        save_path = Path(path)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Save FAISS index
        if self.index:
            faiss.write_index(self.index, str(save_path / "faiss_index.bin"))
        
        # Save chunks and metadata
        with open(save_path / "data.pkl", "wb") as f:
            pickle.dump({
                'chunks': self.chunks,
                'metadata': self.metadata
            }, f)
        
        print(f"💾 Saved FAISS index to {path}")
    
    def load(self, path: str = "data/embeddings"):
        """Load FAISS index and data from disk"""
        load_path = Path(path)
        
        # Load FAISS index
        if (load_path / "faiss_index.bin").exists():
            self.index = faiss.read_index(str(load_path / "faiss_index.bin"))
            print(f"📂 Loaded FAISS index with {self.index.ntotal} vectors")
        
        # Load chunks and metadata
        if (load_path / "data.pkl").exists():
            with open(load_path / "data.pkl", "rb") as f:
                data = pickle.load(f)
                self.chunks = data['chunks']
                self.metadata = data['metadata']
            print(f"📂 Loaded {len(self.chunks)} chunks")