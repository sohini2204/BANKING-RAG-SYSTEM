"""
Complete RAG Pipeline Integrating All Components
FIXED VERSION - Single source, clean responses
"""

from typing import List, Dict
import numpy as np

# Simple logger (no external dependency)
class SimpleLogger:
    def info(self, msg): print(f"ℹ️ {msg}")
    def warning(self, msg): print(f"⚠️ {msg}")
    def success(self, msg): print(f"✅ {msg}")

logger = SimpleLogger()


class RAGPipeline:
    """
    End-to-end RAG Pipeline - FIXED VERSION
    
    FIXES APPLIED:
    1. Uses ONLY top 1 chunk (prevents document mixing)
    2. Intent-based document filtering
    3. Higher relevance threshold (0.6)
    4. Single source attribution
    5. Realistic confidence scores
    """
    
    def __init__(self, vector_store):
        self.vector_store = vector_store
    
    def retrieve(self, query: str, top_k: int = 5) -> List[Dict]:
        """Retrieve relevant chunks"""
        return self.vector_store.search(query, k=top_k)
    
    def _detect_query_intent(self, query: str) -> str:
        """
        Detect which banking product the user is asking about
        
        Returns:
            'home_loan', 'personal_loan', 'fixed_deposit', 'education_loan', or None
        """
        query_lower = query.lower()
        
        # Home Loan keywords
        home_keywords = ['home', 'housing', 'mortgage', 'house', 'property']
        for keyword in home_keywords:
            if keyword in query_lower:
                return 'home_loan'
        
        # Personal Loan keywords
        personal_keywords = ['personal', 'individual', 'unsecured']
        for keyword in personal_keywords:
            if keyword in query_lower:
                return 'personal_loan'
        
        # Fixed Deposit keywords
        fd_keywords = ['fixed', 'deposit', 'fd', 'term deposit']
        for keyword in fd_keywords:
            if keyword in query_lower:
                return 'fixed_deposit'
        
        # Education Loan keywords
        edu_keywords = ['education', 'student', 'study', 'college', 'university', 'abroad']
        for keyword in edu_keywords:
            if keyword in query_lower:
                return 'education_loan'
        
        return None
    
    def generate(self, query: str, retrieved_chunks: List[Dict]) -> Dict:
        """
        Generate response from retrieved chunks
        FIXED: Uses only top chunk with intent filtering
        """
        if not retrieved_chunks:
            return {
                'response': "I couldn't find relevant information. Please ask about home loans, education loans, personal loans, or fixed deposits.",
                'confidence': 0.0,
                'sources': [],
                'used_chunks': 0,
                'retrieved_chunks': []
            }
        
        # Step 1: Detect query intent
        intent = self._detect_query_intent(query)
        
        # Step 2: Filter chunks by intent (if detected)
        filtered_chunks = retrieved_chunks
        if intent:
            intent_chunks = [c for c in retrieved_chunks 
                           if c['metadata'].get('doc_type') == intent]
            if intent_chunks:
                filtered_chunks = intent_chunks
                logger.info(f"Intent detected: {intent}, filtered to {len(intent_chunks)} chunks")
        
        # Step 3: Filter by relevance threshold (0.6 - strict)
        threshold = 0.6
        relevant_chunks = [c for c in filtered_chunks if c['similarity_score'] >= threshold]
        
        if not relevant_chunks:
            # Try lower threshold if no results
            threshold = 0.4
            relevant_chunks = [c for c in filtered_chunks if c['similarity_score'] >= threshold]
            
            if not relevant_chunks:
                return {
                    'response': f"The retrieved information has low relevance to your query. Please rephrase your question or ask about specific banking products.",
                    'confidence': 0.3,
                    'sources': [c['metadata'].get('source', 'unknown') for c in filtered_chunks[:1]],
                    'used_chunks': 0,
                    'retrieved_chunks': filtered_chunks[:3]
                }
        
        # Step 4: Use ONLY the top chunk (prevents mixing)
        top_chunk = relevant_chunks[0]
        
        # Step 5: Build response from single chunk
        response = top_chunk['content'].strip()
        
        # Clean up the response (remove extra whitespace)
        response = ' '.join(response.split())
        
        # Step 6: Add contextual emoji prefix based on query
        query_lower = query.lower()
        if 'interest' in query_lower or 'rate' in query_lower:
            response = f"📊 Interest Rate Information:\n{response}"
        elif 'eligible' in query_lower or 'eligibility' in query_lower or 'criteria' in query_lower:
            response = f"✅ Eligibility Criteria:\n{response}"
        elif 'amount' in query_lower or 'maximum' in query_lower or 'minimum' in query_lower:
            response = f"💰 Loan Amount Information:\n{response}"
        else:
            response = f"🏦 Banking Information:\n{response}"
        
        # Step 7: Calculate confidence (based on similarity score)
        confidence = top_chunk['similarity_score']
        
        # Step 8: Get source (single source only)
        sources = [top_chunk['metadata'].get('source', 'unknown')]
        
        logger.success(f"Generated response from: {sources[0]} (confidence: {confidence:.2f})")
        
        return {
            'response': response,
            'confidence': round(confidence, 2),
            'sources': sources,
            'used_chunks': 1,
            'retrieved_chunks': retrieved_chunks[:3]  # For debug
        }
    
    def query(self, query: str, top_k: int = 5) -> Dict:
        """Complete RAG pipeline: Retrieve -> Generate"""
        # Step 1: Retrieve relevant chunks
        retrieved = self.retrieve(query, top_k)
        
        # Step 2: Generate response
        result = self.generate(query, retrieved)
        
        # Step 3: Add metadata
        result['retrieved_chunks_count'] = len(retrieved)
        result['query'] = query
        
        return result


# Test the pipeline
if __name__ == "__main__":
    print("Testing RAG Pipeline...")
    
    # Mock vector store for testing
    class MockVectorStore:
        def search(self, query, k=5):
            return [
                {
                    'content': 'Home Loan: Salaried individuals: 8.5% to 10.5% per annum',
                    'similarity_score': 0.75,
                    'metadata': {'source': 'home_loan_policy.txt', 'doc_type': 'home_loan'}
                },
                {
                    'content': 'Personal Loan: Interest rate 10.5% to 15.5%',
                    'similarity_score': 0.45,
                    'metadata': {'source': 'personal_loan_terms.txt', 'doc_type': 'personal_loan'}
                }
            ]
    
    pipeline = RAGPipeline(MockVectorStore())
    result = pipeline.query("What are home loan interest rates?")
    
    print(f"\nResult:")
    print(f"  Sources: {result['sources']}")
    print(f"  Confidence: {result['confidence']}")
    print(f"  Response preview: {result['response'][:100]}...")
    
    # Verify only one source
    if len(result['sources']) == 1:
        print("\n✅ PASS: Single source only")
    else:
        print(f"\n❌ FAIL: Multiple sources found: {result['sources']}")