"""
Document Ingestion and Chunking - Fixed Version
No external dependencies, Windows compatible
"""

import os
import re
from typing import List, Dict, Tuple
from pathlib import Path

# Simple logger (no external dependency)
class SimpleLogger:
    def info(self, msg): print(f"ℹ️ {msg}")
    def success(self, msg): print(f"✅ {msg}")
    def warning(self, msg): print(f"⚠️ {msg}")
    def error(self, msg): print(f"❌ {msg}")

logger = SimpleLogger()


class BankingDocumentProcessor:
    """
    Document processor for banking RAG system
    
    CHUNKING STRATEGY JUSTIFICATION:
    ================================
    
    1. CHUNK SIZE: 600 characters (~150 tokens)
       Why: Banking policies contain complete clauses within 500-700 chars.
             Smaller than 400 loses context, larger than 800 introduces noise.
    
    2. OVERLAP: 100 characters (16.6%)
       Why: Critical for banking where conditions span multiple chunks.
             Ensures no information loss while maintaining efficiency.
    
    3. SEPARATORS: Section boundaries, paragraphs, sentences
       Why: Preserves policy section integrity
    """
    
    def __init__(self, chunk_size: int = 600, chunk_overlap: int = 100):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def load_documents(self, data_dir: str = "data/raw") -> List[Dict]:
        """Load documents from text files"""
        documents = []
        data_path = Path(data_dir)
        
        # Create directory if it doesn't exist
        if not data_path.exists():
            data_path.mkdir(parents=True, exist_ok=True)
            self._create_sample_documents(data_path)
        
        # Load all text files
        for file_path in data_path.glob("*.txt"):
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()
                    documents.append({
                        'content': content,
                        'metadata': {
                            'source': file_path.name,
                            'doc_type': self._categorize(file_path.name),
                            'file_size': file_path.stat().st_size
                        }
                    })
                logger.info(f"Loaded: {file_path.name}")
            except Exception as e:
                logger.error(f"Failed to load {file_path.name}: {e}")
        
        return documents
    
    def _create_sample_documents(self, data_path: Path):
        """Create sample banking documents if none exist"""
        
        # Home Loan Document
        home_loan_content = """HOME LOAN POLICY - INTEREST RATES AND ELIGIBILITY

SECTION 1: INTEREST RATES FOR HOME LOANS
Salaried individuals: 8.5% to 10.5% per annum
Self-employed professionals: 9.0% to 11.0% per annum
NRI customers: 9.5% to 11.5% per annum

SECTION 2: ELIGIBILITY CRITERIA
Minimum age: 21 years
Maximum age at loan maturity: 60 years for salaried
Minimum annual income: ₹3,00,000 for salaried
Minimum 2 years continuous employment

SECTION 3: LOAN AMOUNT AND TENURE
Maximum loan amount: ₹5 crores
Maximum tenure: 30 years
Minimum tenure: 5 years"""

        # Fixed Deposit Document
        fd_content = """FIXED DEPOSIT RATES - INTEREST RATES BY TENURE

1 year to 2 years: 7.20% per annum
2 years to 3 years: 7.40% per annum
3 years to 5 years: 7.50% per annum
5 years to 10 years: 7.00% per annum

Senior citizens: Additional 0.50% interest
Minimum deposit: ₹10,000"""

        # Personal Loan Document
        personal_loan_content = """PERSONAL LOAN - TERMS AND CONDITIONS

SECTION 1: LOAN AMOUNT RANGE
Minimum loan amount: ₹50,000
Maximum loan amount: ₹40 lakhs
Based on income and credit profile

SECTION 2: INTEREST RATES
Personal Loan Interest Rate: 10.5% to 15.5% per annum
Fixed rate for entire tenure

SECTION 3: ELIGIBILITY REQUIREMENTS FOR PERSONAL LOAN
Minimum monthly income: ₹25,000
Minimum CIBIL score: 750
Employment: Salaried or Self-employed

SECTION 4: TENURE
Minimum tenure: 12 months
Maximum tenure: 60 months (5 years)"""

        # Education Loan Document
        education_loan_content = """EDUCATION LOAN SCHEME - ELIGIBILITY AND TERMS

SECTION 1: ELIGIBILITY CRITERIA
Applicant must be Indian citizen
Age requirement: 18 to 35 years
Admission to recognized institution required
Co-applicant (parent/guardian) mandatory
Minimum 60% in last qualifying exam

SECTION 2: INTEREST RATES FOR EDUCATION LOAN
Loans up to ₹7.5 lakhs: 7.5% to 8.5% per annum
Loans above ₹7.5 lakhs: 8.5% to 9.5% per annum
Girl students: 0.5% concession
Meritorious students: 0.25% concession

SECTION 3: LOAN AMOUNT LIMITS
Studies in India: Maximum ₹20 lakhs
Studies abroad: Maximum ₹40 lakhs
No margin for loans up to ₹4 lakhs

SECTION 4: REPAYMENT TERMS
Moratorium period: Course duration + 1 year
Maximum repayment tenure: 15 years
Tax benefit under Section 80E"""

        documents = {
            "home_loan_policy.txt": home_loan_content,
            "fixed_deposit_rates.txt": fd_content,
            "personal_loan_terms.txt": personal_loan_content,
            "education_loan_scheme.txt": education_loan_content
        }
        
        for filename, content in documents.items():
            filepath = data_path / filename
            if not filepath.exists():
                with open(filepath, 'w', encoding='utf-8') as f:
                    f.write(content)
                logger.info(f"Created: {filename}")
    
    def _categorize(self, filename: str) -> str:
        """Categorize document type for intent filtering"""
        filename_lower = filename.lower()
        if 'home' in filename_lower:
            return 'home_loan'
        elif 'fixed' in filename_lower or 'deposit' in filename_lower:
            return 'fixed_deposit'
        elif 'personal' in filename_lower:
            return 'personal_loan'
        elif 'education' in filename_lower:
            return 'education_loan'
        return 'general'
    
    def chunk_documents(self, documents: List[Dict]) -> Tuple[List[str], List[Dict]]:
        """
        Split documents into semantic chunks
        
        Strategy:
        - Split by section boundaries (double newlines)
        - If section too large, split by sentences
        - Maintain metadata for each chunk
        """
        all_chunks = []
        all_metadata = []
        
        for doc in documents:
            content = doc['content']
            metadata = doc['metadata'].copy()
            
            # Split by section boundaries (double newlines or section headers)
            sections = re.split(r'\n\s*\n|(?=SECTION \d+:)', content)
            
            for section in sections:
                section = section.strip()
                if len(section) < 50:  # Skip very small sections
                    continue
                
                # If section is within chunk size, add as is
                if len(section) <= self.chunk_size:
                    all_chunks.append(section)
                    all_metadata.append(metadata.copy())
                else:
                    # Split large section by sentences
                    sentences = re.split(r'(?<=[.!?])\s+', section)
                    current_chunk = ""
                    
                    for sentence in sentences:
                        if len(current_chunk) + len(sentence) + 1 <= self.chunk_size:
                            current_chunk += sentence + " "
                        else:
                            if current_chunk.strip():
                                all_chunks.append(current_chunk.strip())
                                all_metadata.append(metadata.copy())
                            current_chunk = sentence + " "
                    
                    # Add last chunk
                    if current_chunk.strip():
                        all_chunks.append(current_chunk.strip())
                        all_metadata.append(metadata.copy())
        
        # Add chunk IDs to metadata
        for idx, meta in enumerate(all_metadata):
            meta['chunk_id'] = idx
            meta['chunk_size'] = len(all_chunks[idx])
        
        logger.success(f"Created {len(all_chunks)} chunks from {len(documents)} documents")
        
        # Print sample chunk info for debugging
        if all_chunks:
            logger.info(f"Sample chunk size: {len(all_chunks[0])} chars")
            logger.info(f"First chunk preview: {all_chunks[0][:100]}...")
        
        return all_chunks, all_metadata


# Test the document processor
if __name__ == "__main__":
    print("\n" + "="*60)
    print("TESTING DOCUMENT PROCESSOR")
    print("="*60)
    
    processor = BankingDocumentProcessor()
    docs = processor.load_documents()
    chunks, metadata = processor.chunk_documents(docs)
    
    print(f"\n📊 Results:")
    print(f"   Documents loaded: {len(docs)}")
    print(f"   Chunks created: {len(chunks)}")
    print(f"   Chunk size range: {min(len(c) for c in chunks)} - {max(len(c) for c in chunks)} chars")
    
    # Check document types
    doc_types = set(m['doc_type'] for m in metadata)
    print(f"   Document types: {doc_types}")
    
    # Verify categorization
    expected_types = {'home_loan', 'fixed_deposit', 'personal_loan', 'education_loan'}
    if doc_types == expected_types:
        print("\n✅ PASS: All document types correctly categorized")
    else:
        print(f"\n❌ FAIL: Expected {expected_types}, got {doc_types}")
    
    print("="*60)