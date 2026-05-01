# Banking RAG System

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/banking-rag-system.git
cd banking-rag-system

# 2. Create virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the server
python -m uvicorn src.api:app --reload --port 8000