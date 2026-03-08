# RAG Pipeline Optimizer 🚀

<div align="center">

![RAG Pipeline Optimizer](https://img.shields.io/badge/RAG-Pipeline%20Optimizer-blue?style=for-the-badge)
![Python](https://img.shields.io/badge/Python-3.11+-green?style=for-the-badge&logo=python)
![React](https://img.shields.io/badge/React-18-blue?style=for-the-badge&logo=react)
![FastAPI](https://img.shields.io/badge/FastAPI-0.104-teal?style=for-the-badge&logo=fastapi)
![Docker](https://img.shields.io/badge/Docker-Ready-blue?style=for-the-badge&logo=docker)

**Stop guessing. Start optimizing your RAG pipeline.**

[Features](#features) • [Quick Start](#quick-start) • [Architecture](#architecture) • [API](#api-documentation) • [Deployment](#deployment)

</div>

---

## 📋 Overview

Every company has a RAG (Retrieval-Augmented Generation) system. Almost no company knows if their RAG is optimal. 

**Is `chunk_size=512` better than `1024`?** 
**Is Cohere-v3 a better embedder than OpenAI for your data?**

They're just guessing. Until now.

The **RAG Pipeline Optimizer** runs your queries through 4 different RAG strategies in parallel and uses Google Gemini as an AI judge to evaluate which configuration works best for YOUR specific data.

---

## ✨ Features

### 🎯 4 Pipeline Strategies
Compare different combinations of:
- **Chunking**: 256, 512, 1024 token chunks
- **Embeddings**: Google Gemini, Cohere
- **Reranking**: Enabled/Disabled
- **Top-K Retrieval**: 3, 4, 5 results

### 🤖 AI-Powered Evaluation
Google Gemini judges each response on 5 metrics:
- **Accuracy**: Factual correctness
- **Relevance**: Query alignment
- **Completeness**: Answer coverage
- **Coherence**: Response clarity
- **Groundedness**: Context fidelity

### 📊 Beautiful Analytics Dashboard
- Real-time comparison charts
- Win rate tracking
- Cost analysis
- Performance trends
- Actionable recommendations

### 🚀 Production Ready
- Docker containerization
- Render deployment config
- CORS configured
- Health checks
- Persistent storage

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                         React Frontend                               │
│  ┌─────────┐  ┌─────────────┐  ┌──────────────┐  ┌───────────────┐  │
│  │ Upload  │  │   Query     │  │   Results    │  │   Analytics   │  │
│  │  Docs   │  │  Interface  │  │  Dashboard   │  │   Dashboard   │  │
│  └────┬────┘  └──────┬──────┘  └──────────────┘  └───────────────┘  │
└───────┼──────────────┼──────────────────────────────────────────────┘
        │              │
        ▼              ▼
┌─────────────────────────────────────────────────────────────────────┐
│                       FastAPI Backend                                │
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │                    RAG Pipeline Manager                      │    │
│  │  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐       │    │
│  │  │Pipeline A│ │Pipeline B│ │Pipeline C│ │Pipeline D│       │    │
│  │  │ 256 tok  │ │ 1024 tok │ │ 512 tok  │ │ 512 tok  │       │    │
│  │  │ Gemini   │ │ Gemini   │ │ Gemini   │ │ Cohere   │       │    │
│  │  │ No rerank│ │ No rerank│ │ Rerank   │ │ Rerank   │       │    │
│  │  └──────────┘ └──────────┘ └──────────┘ └──────────┘       │    │
│  └─────────────────────────────────────────────────────────────┘    │
│  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐     │
│  │ Document Proc.  │  │  Vector Store   │  │ Gemini Evaluator│     │
│  └─────────────────┘  └─────────────────┘  └─────────────────┘     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.11+
- Node.js 18+
- Google Gemini API key (free tier available!)
- (Optional) Cohere API key

### Option 1: Docker Compose (Recommended)

```bash
# Clone the repository
git clone https://github.com/yourusername/rag-pipeline-optimizer.git
cd rag-pipeline-optimizer

# Create environment file
cp .env.example .env
# Edit .env and add your API keys

# Start with Docker Compose
docker-compose up --build
```

Access the app at `http://localhost:3000`

### Option 2: Manual Setup

#### Backend

```bash
cd backend

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Set environment variables
export GEMINI_API_KEY=your-gemini-key-here
export COHERE_API_KEY=your-key-here  # Optional

# Run the server
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

#### Frontend

```bash
cd frontend

# Install dependencies
npm install

# Start development server
npm start
```

Access the app at `http://localhost:3000`

---

## 📡 API Documentation

### Endpoints

#### Health Check
```http
GET /health
```

#### Upload Documents
```http
POST /upload
Content-Type: multipart/form-data

files: [file1.pdf, file2.txt, ...]
session_id: (optional) existing session ID
```

Response:
```json
{
  "session_id": "abc123",
  "documents_processed": 3,
  "documents": [...],
  "message": "Documents uploaded and indexed successfully"
}
```

#### Query Pipelines
```http
POST /query
Content-Type: application/json

{
  "session_id": "abc123",
  "query": "What is the vacation policy?"
}
```

Response:
```json
{
  "query": "What is the vacation policy?",
  "results": [
    {
      "pipeline_name": "pipeline_c_reranking",
      "strategy": {...},
      "response": "Based on the documents...",
      "scores": {
        "accuracy": 0.92,
        "relevance": 0.95,
        "completeness": 0.88,
        "coherence": 0.94,
        "groundedness": 0.91,
        "overall": 0.92
      },
      "latency_ms": 1234.5,
      "cost_estimate": 0.0045
    },
    ...
  ],
  "recommendation": {
    "best_overall": {...},
    "summary": "For your data, Pipeline C is 20% more accurate..."
  }
}
```

#### Get Analytics
```http
GET /sessions/{session_id}/analytics
```

#### Get Pipeline Configs
```http
GET /pipelines
```

---

## 🔧 Pipeline Configurations

| Pipeline | Chunk Size | Overlap | Embedding | Reranking | Top-K |
|----------|-----------|---------|-----------|-----------|-------|
| **A** | 256 | 25 | OpenAI Small | No | 5 |
| **B** | 1024 | 100 | OpenAI Small | No | 3 |
| **C** | 512 | 50 | OpenAI Large | Yes | 5 |
| **D** | 512 | 100 | Cohere v3 | Yes | 4 |

---

## 🌐 Deployment

### Deploy to Render

1. Fork this repository
2. Create a new Render account at [render.com](https://render.com)
3. Click "New" → "Blueprint"
4. Connect your GitHub repository
5. Add environment variables:
   - `OPENAI_API_KEY`
   - `COHERE_API_KEY` (optional)
6. Deploy!

The `render.yaml` file automatically configures:
- Backend API service
- Frontend static site
- Environment variables
- Health checks

### Deploy with Docker

```bash
# Build and run
docker-compose up --build -d

# View logs
docker-compose logs -f

# Stop
docker-compose down
```

---

## 📁 Project Structure

```
rag-pipeline-optimizer/
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py              # FastAPI application
│   │   └── services/
│   │       ├── document_processor.py
│   │       ├── rag_pipelines.py
│   │       ├── embeddings.py
│   │       ├── vector_store.py
│   │       ├── llm_service.py
│   │       ├── evaluator.py
│   │       └── storage.py
│   ├── requirements.txt
│   ├── Dockerfile
│   └── .env.example
├── frontend/
│   ├── public/
│   │   └── index.html
│   ├── src/
│   │   ├── components/
│   │   │   ├── Header.js
│   │   │   ├── Hero.js
│   │   │   ├── FileUpload.js
│   │   │   ├── QueryInterface.js
│   │   │   ├── ResultsDashboard.js
│   │   │   ├── AnalyticsDashboard.js
│   │   │   ├── PipelineConfigs.js
│   │   │   └── Footer.js
│   │   ├── services/
│   │   │   └── api.js
│   │   ├── App.js
│   │   ├── index.js
│   │   └── index.css
│   ├── package.json
│   ├── tailwind.config.js
│   ├── Dockerfile
│   └── nginx.conf
├── docker-compose.yml
├── render.yaml
├── .env.example
├── .gitignore
└── README.md
```

---

## 🛠️ Tech Stack

### Backend
- **FastAPI** - Modern Python web framework
- **Pydantic** - Data validation
- **httpx** - Async HTTP client
- **NumPy** - Vector operations

### Frontend
- **React 18** - UI framework
- **Tailwind CSS** - Styling
- **Framer Motion** - Animations
- **Recharts** - Charts and visualizations
- **React Dropzone** - File uploads

### AI/ML
- **OpenAI GPT-4o** - Response generation & evaluation
- **OpenAI Embeddings** - Text embeddings
- **Cohere Embed v3** - Alternative embeddings

### Infrastructure
- **Docker** - Containerization
- **Nginx** - Reverse proxy
- **Render** - Cloud deployment

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- OpenAI for GPT-4o and embeddings
- Cohere for embedding alternatives
- The FastAPI and React communities

---

<div align="center">

**Built with ❤️ for better RAG pipelines**

[⬆ Back to Top](#rag-pipeline-optimizer-)

</div>
