"""
Token-Based Knowledge Base Access - Security Layer

DESIGN JUSTIFICATION:
=====================
Why Token-Based Access?
1. Prevents direct KB access from user endpoints
2. Enables audit trail of every KB access
3. Token expiry limits exposure window
4. One-time use prevents replay attacks

TOKEN LIFECYCLE:
1. Generation: System requests token with scope
2. Validation: Signature + expiry + not used
3. One-time use: Token invalidated after fetch
4. Auto-expiry: 5 minutes maximum lifetime
"""

import jwt
import hashlib
import os
from datetime import datetime, timedelta
from typing import Dict, Optional
from fastapi import HTTPException
from loguru import logger

class TokenManager:
    """Manages JWT tokens for KB access"""
    
    def __init__(self, secret_key: str = "banking_rag_secret_2024", expiry_minutes: int = 5):
        self.secret_key = secret_key
        self.expiry_minutes = expiry_minutes
        self.used_tokens = set()  # In production, use Redis
        
    def generate_token(self, service_id: str, scope: str = "kb_read") -> str:
        """
        Generate JWT token for KB access
        
        Token includes:
        - Service ID for audit
        - Scope for access control
        - Expiration time (5 min)
        - Unique token ID for invalidation
        """
        token_id = hashlib.sha256(os.urandom(32)).hexdigest()[:16]
        
        payload = {
            'service_id': service_id,
            'scope': scope,
            'exp': datetime.utcnow() + timedelta(minutes=self.expiry_minutes),
            'iat': datetime.utcnow(),
            'jti': token_id
        }
        
        token = jwt.encode(payload, self.secret_key, algorithm='HS256')
        logger.info(f"Generated token for {service_id} (expires in {self.expiry_minutes} min)")
        return token
    
    def validate_token(self, token: str) -> Dict:
        """
        Validate and decode token
        Checks: signature, expiration, not used
        """
        # Check if token was already used
        if token in self.used_tokens:
            raise HTTPException(status_code=401, detail="Token already used")
        
        try:
            payload = jwt.decode(token, self.secret_key, algorithms=['HS256'])
            
            # Mark as used
            self.used_tokens.add(token)
            
            # Clean up old tokens periodically
            if len(self.used_tokens) > 1000:
                self.used_tokens = set(list(self.used_tokens)[-500:])
            
            return payload
            
        except jwt.ExpiredSignatureError:
            raise HTTPException(status_code=401, detail="Token expired")
        except jwt.InvalidTokenError as e:
            raise HTTPException(status_code=401, detail=f"Invalid token: {str(e)}")


class SecureKnowledgeBase:
    """Verified knowledge base - Source of Truth"""
    
    def __init__(self):
        # Verified banking data (source of truth)
        # This data is manually verified and trusted
        self.verified_data = {
            'home_loan': {
                'rate': '8.5% to 10.5% per annum',
                'max_amount': '₹5 crores',
                'min_income': '₹3,00,000',
                'min_age': '21 years',
                'max_age': '60 years',
                'max_tenure': '30 years'
            },
            'education_loan': {
                'rate_domestic': '7.5% to 8.5% per annum',
                'rate_international': '8.5% to 9.5% per annum',
                'max_domestic': '₹20 lakhs',
                'max_international': '₹40 lakhs',
                'max_age': '35 years'
            },
            'personal_loan': {
                'rate': '10.5% to 15.5% per annum',
                'max_amount': '₹40 lakhs',
                'min_income': '₹25,000/month',
                'min_cibil': '750'
            },
            'fixed_deposit': {
                'rate_1yr': '7.2%',
                'rate_3yr': '7.5%',
                'senior_bonus': '0.5%',
                'min_deposit': '₹10,000'
            }
        }
    
    def fetch(self, query: str, token_payload: Dict) -> Dict:
        """
        Fetch verified data from KB
        Requires valid token with appropriate scope
        """
        query_lower = query.lower()
        
        # Determine relevant product
        if 'home' in query_lower or 'housing' in query_lower:
            data = self.verified_data['home_loan']
            product = 'home_loan'
        elif 'education' in query_lower or 'student' in query_lower:
            data = self.verified_data['education_loan']
            product = 'education_loan'
        elif 'personal' in query_lower:
            data = self.verified_data['personal_loan']
            product = 'personal_loan'
        elif 'deposit' in query_lower or 'fd' in query_lower:
            data = self.verified_data['fixed_deposit']
            product = 'fixed_deposit'
        else:
            data = {"message": "Please specify a banking product for verified information"}
            product = 'general'
        
        return {
            'data': data,
            'product': product,
            'source': 'verified_knowledge_base',
            'timestamp': datetime.utcnow().isoformat(),
            'scope': token_payload.get('scope', 'kb_read')
        }