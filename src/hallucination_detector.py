"""
Hallucination Detection - Critical for Banking Domain

3-LAYER DETECTION STRATEGY:
===========================
1. Semantic Similarity: Compare response to retrieved context
   - Threshold: 0.7 (empirically determined for banking)
   - Below threshold = likely hallucination
   
2. Claim Verification: Break response into verifiable claims
   - Extract key claims (sentences with banking entities)
   - Verify each against retrieved chunks
   - Multiple unverified claims = hallucination
   
3. Numerical Consistency: Verify numbers in response
   - Banking domain critical: rates, amounts, tenures
   - Any number not in context = high confidence hallucination
   
FALLBACK MECHANISM:
- If hallucination detected -> trigger KB fallback
- Regenerate response from verified KB data
- Never return unverified response to user
"""

import re
from typing import List, Dict, Tuple
from sentence_transformers import SentenceTransformer, util
from loguru import logger

class HallucinationDetector:
    def __init__(self, similarity_threshold: float = 0.7):
        self.threshold = similarity_threshold
        self.embedder = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
        
    def detect(self, response: str, retrieved_chunks: List[str]) -> Dict:
        """
        Detect hallucinations using 3-layer approach
        
        Returns:
            {
                'is_hallucinated': bool,
                'confidence': float,
                'reasoning': str,
                'details': {...}
            }
        """
        if not retrieved_chunks:
            return {
                'is_hallucinated': True,
                'confidence': 0.0,
                'reasoning': "No context available for verification",
                'details': {'similarity': 0.0, 'unverified_claims': 0, 'num_mismatches': 0}
            }
        
        context = " ".join(retrieved_chunks)
        
        # Layer 1: Semantic Similarity
        similarity = self._check_semantic_similarity(response, context)
        
        # Layer 2: Claim Verification
        claim_result = self._verify_claims(response, retrieved_chunks)
        
        # Layer 3: Numerical Consistency
        num_result = self._check_numerical_consistency(response, context)
        
        # Combine results
        is_hallucinated = False
        reasons = []
        
        if similarity < self.threshold:
            is_hallucinated = True
            reasons.append(f"Low semantic similarity ({similarity:.2f} < {self.threshold})")
        
        if claim_result['unverified_count'] > 0:
            is_hallucinated = True
            reasons.append(f"{claim_result['unverified_count']} unverified claims")
        
        if num_result['mismatch_count'] > 0:
            is_hallucinated = True
            reasons.append(f"{num_result['mismatch_count']} numerical mismatch(es)")
        
        # Calculate confidence (inverse of hallucination likelihood)
        confidence = 1.0
        confidence -= (1 - similarity) * 0.5  # Weighted: similarity matters most
        if claim_result['total_claims'] > 0:
            confidence -= (claim_result['unverified_count'] / claim_result['total_claims']) * 0.3
        if num_result['total_numbers'] > 0:
            confidence -= (num_result['mismatch_count'] / num_result['total_numbers']) * 0.2
        
        confidence = max(0.0, min(1.0, confidence))
        
        return {
            'is_hallucinated': is_hallucinated,
            'confidence': round(confidence, 2),
            'reasoning': "; ".join(reasons) if reasons else "Response is grounded in context",
            'details': {
                'similarity_score': round(similarity, 3),
                'unverified_claims': claim_result['unverified_count'],
                'total_claims': claim_result['total_claims'],
                'num_mismatches': num_result['mismatch_count'],
                'total_numbers': num_result['total_numbers']
            }
        }
    
    def _check_semantic_similarity(self, response: str, context: str) -> float:
        """Calculate semantic similarity between response and context"""
        response_emb = self.embedder.encode(response, convert_to_tensor=True)
        context_emb = self.embedder.encode(context[:2000], convert_to_tensor=True)  # Limit context length
        similarity = util.cos_sim(response_emb, context_emb).item()
        return similarity
    
    def _verify_claims(self, response: str, chunks: List[str]) -> Dict:
        """Split response into claims and verify each against context"""
        # Extract key sentences (claims)
        sentences = re.split(r'[.!?]+', response)
        claims = [s.strip() for s in sentences if len(s.strip()) > 20 and any(
            word in s.lower() for word in ['rate', 'interest', 'eligible', 'amount', 'loan', 'deposit']
        )]
        
        verified_count = 0
        for claim in claims:
            claim_emb = self.embedder.encode(claim, convert_to_tensor=True)
            
            for chunk in chunks:
                chunk_emb = self.embedder.encode(chunk[:500], convert_to_tensor=True)
                similarity = util.cos_sim(claim_emb, chunk_emb).item()
                if similarity > 0.6:  # Claim is supported if similarity > 0.6
                    verified_count += 1
                    break
        
        return {
            'total_claims': len(claims),
            'verified_count': verified_count,
            'unverified_count': len(claims) - verified_count
        }
    
    def _check_numerical_consistency(self, response: str, context: str) -> Dict:
        """Verify numbers in response exist in context"""
        # Extract numbers from response (percentages, currency, plain numbers)
        patterns = [
            r'\d+(?:\.\d+)?%',           # Percentages (8.5%)
            r'₹\d+(?:,\d+)*(?:\.\d+)?',  # Indian Rupee amounts
            r'\d+(?:,\d+)*(?:\.\d+)?',   # Plain numbers
        ]
        
        response_numbers = set()
        for pattern in patterns:
            matches = re.findall(pattern, response)
            response_numbers.update(matches)
        
        # Extract numbers from context
        context_numbers = set()
        for pattern in patterns:
            matches = re.findall(pattern, context)
            context_numbers.update(matches)
        
        # Find mismatches
        mismatches = response_numbers - context_numbers
        
        return {
            'total_numbers': len(response_numbers),
            'mismatch_count': len(mismatches),
            'mismatch_examples': list(mismatches)[:3]
        }


# Test hallucination detection
if __name__ == "__main__":
    detector = HallucinationDetector()
    
    # Test with grounded response
    response = "Home loan interest rate is 8.5% for salaried individuals"
    context = ["Home loan rates for salaried: 8.5% to 10.5%"]
    
    result = detector.detect(response, context)
    print(f"Grounded test - Hallucinated: {result['is_hallucinated']}")
    
    # Test with hallucinated response
    response = "Home loan interest rate is 5.5%"  # Wrong number
    result = detector.detect(response, context)
    print(f"Hallucinated test - Hallucinated: {result['is_hallucinated']}")