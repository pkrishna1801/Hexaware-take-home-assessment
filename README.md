# Document Ingestion & Hybrid Search System

## Elasticsearch Setup (Required)
Before running this project, ensure **Elasticsearch 8.11.0** (or higher) is running locally with ML features enabled.  
Run the following to start Elasticsearch in Docker:

```bash
docker run -d   --name elasticsearch   -p 9200:9200   -p 9300:9300   -e "discovery.type=single-node"   -e "xpack.security.enabled=false"   docker.elastic.co/elasticsearch/elasticsearch:8.11.0
```

Once started, verify the cluster is online:
```bash
curl -X GET "localhost:9200/"
```

Enable **ELSER** model for semantic search:
```bash
# Disable upgrade mode (if active)
curl -X POST "localhost:9200/_ml/set_upgrade_mode?enabled=false"

# Start a trial license with ML features
curl -X POST "localhost:9200/_license/start_trial?acknowledge=true"

# Install and deploy the ELSER model
curl -X PUT "localhost:9200/_ml/trained_models/.elser_model_2?wait_for_completion=true"   -H "Content-Type: application/json"   -d '{
    "input": {
      "field_names": ["text_field"]
    }
  }'

curl -X POST "localhost:9200/_ml/trained_models/.elser_model_2/deployment/_start?wait_for=started"
```

---

## Overview
This project implements an **AI-powered document ingestion and retrieval pipeline** with support for **Google Drive PDF ingestion, Elasticsearch indexing, and hybrid search** (ELSER, dense embeddings, and BM25 with Reciprocal Rank Fusion).  
The system enables fast and accurate document search through a **FastAPI backend** and a **Streamlit-based frontend**.

Key Features:
- Ingest PDFs directly from a shared Google Drive folder.
- Automatic text extraction, chunking, and metadata enrichment.
- Indexing into Elasticsearch with:
  - **ELSER** (Elastic Learned Sparse Encoder Representations).
  - **Dense embeddings** via `sentence-transformers`.
  - **BM25 keyword search**.
- Retrieval using:
  - ELSER-only mode.
  - Hybrid search (ELSER + Dense + BM25).
- REST API (FastAPI) and interactive UI (Streamlit).
- Configurable via `.env` file.

---

## Architecture
1. **Ingestion Pipeline**
   - Downloads PDFs from Google Drive using `gdown`.
   - Splits text into overlapping chunks.
   - Adds metadata: filename, drive URL, page, chunk index, etc.
   - Encodes chunks with both ELSER and dense embeddings.
   - Stores content in Elasticsearch with hybrid-ready mappings.

2. **Indexing**
   - ELSER sparse embeddings (`text_expansion` queries).
   - Dense embeddings (`cosine similarity`).
   - Raw text for BM25 search.

3. **Retrieval**
   - Configurable mode: ELSER-only or Hybrid.
   - Reciprocal Rank Fusion (RRF) to combine multiple rankings.
   - Response enriched with citations and snippets.

---

## Project Structure
```
.
├── app.py              # Streamlit frontend
├── main.py             # FastAPI backend service
├── config.py           # Configuration management via Pydantic
├── es_manager.py       # Elasticsearch setup and indexing
├── gdown_manager.py    # Google Drive download manager
├── pdf_processor.py    # PDF text extraction and chunking
├── queryEngine.py      # HybridSearchAssistant (ELSER + Dense + BM25 + RAG)
├── models.py           # Data models for documents and chunks
├── requirements.txt    # Dependencies
├── .env                # Environment configuration
```

---

## Setup Instructions

### 1. Prerequisites
- Python 3.9+
- Docker (for running Elasticsearch)
- Google Drive shared folder link (configured in `.env`)

### 2. Clone Repository
```bash
git clone <repository_url>
cd <repository_name>
```

### 3. Create Virtual Environment
```bash
python -m venv venv
source venv/bin/activate   # Mac/Linux
venv\Scripts\activate      # Windows
```

### 4. Install Dependencies
```bash
pip install -r requirements.txt
```

### 5. Configure Environment
Update `.env` with your settings:
```ini
GDRIVE_FOLDER_URL=<your_google_drive_folder>
ELASTICSEARCH_URL=http://localhost:9200
INDEX_NAME=pdf_documents_hybrid
ELSER_MODEL_ID=.elser_model_2
```

### 6. Run FastAPI Backend
```bash
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```
- API Docs available at: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

### 7. Run Streamlit Frontend
```bash
streamlit run app.py
```
- Opens a browser UI for search and ingestion.

---

## Usage

### Ingestion
- Trigger ingestion via:
  - **Streamlit UI** (sidebar → Start Ingestion).
  - **API**:
    ```bash
    curl -X POST http://127.0.0.1:8000/ingest
    ```

### Query
- From API:
  ```bash
  curl -X GET "http://127.0.0.1:8000/query?question=What+is+AI&mode=hybrid&k=5"
  ```
- From Streamlit UI: enter your query and select search mode (ELSER or Hybrid).

---

## Example API Responses

### Health Check
```json
{
  "status": "healthy",
  "elasticsearch_connected": true,
  "assistant_ready": true,
  "timestamp": "2025-08-28T10:00:00"
}
```

### Query Response
```json
{
  "question": "What are the main themes in the documents?",
  "answer": "The documents primarily discuss ...",
  "citations": [
    {
      "id": 1,
      "title": "sample.pdf",
      "page": 2,
      "snippet": "This section highlights ...",
      "score": 0.87,
      "methods": ["bm25", "elser"]
    }
  ],
  "metadata": {
    "mode": "hybrid",
    "k": 5,
    "total_chunks_found": 12,
    "confidence_score": 0.82
  },
  "processing_time": 1.24
}
```

---

## Requirements
Dependencies are listed in `requirements.txt`. Key libraries:
- FastAPI, Uvicorn
- Elasticsearch Python client
- Sentence-Transformers
- PyMuPDF
- Torch, Transformers
- Streamlit

---

## Logging
- Configurable via `.env` and `config.py`.
- Logs are written to `ingest.log` and console.

---

## Notes
- ELSER requires an Elasticsearch license with **ML features**. Start a trial if needed.
- Adjust `.env` parameters (e.g., `CHUNK_SIZE`, `BATCH_SIZE`, `MAX_WORKERS`) for performance tuning.
