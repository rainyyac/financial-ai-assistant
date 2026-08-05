# TCMB Financial Data AI Powered Chatbot Assistant

An intelligent, modular, RAG-powered financial assistant that dynamically queries and analyzes **Central Bank of the Republic of Türkiye (TCMB)** financial data through the IdealData API.

The project combines **Retrieval-Augmented Generation (RAG)**, **semantic search**, and a **multi-LLM architecture** to transform natural language questions into financial API requests and deliver clear, contextual answers.

---

# Features

- **Multi-LLM Architecture**
  - Factory Pattern implementation for seamless model switching
  - Supports:
    - Anthropic Claude (DEFAULT)
    - Google Gemini
    - Local Qwen (LM Studio/OpenAI-compatible API)
  - No code changes required when changing providers

- **Multi-Language & Tone Support**
  - Automatically detects the user's input language and mirrors it in the response and parameter generation.
  - Configurable fallback language via the `.env` file if the language is ambiguous.

- **Semantic API Routing (RAG)**
  - Uses **Sentence Transformers (`intfloat/multilingual-e5-base`)**
  - Finds the most relevant API endpoints using cosine similarity
  - Dynamically selects the best matching financial services

- **Context-Aware Conversation (Claude Only)**
  - Maintains chat history for natural, multi-turn conversations.
  - Dynamically rewrites ambiguous follow-up questions (e.g., "what about yesterday?") into explicit, standalone search queries for the Vector DB.
  - *Note: Chat history is currently active only for Claude. Local models and Gemini are running statelessly due to context window limitations and performance overhead.*

- **Modern Full Stack**
  - FastAPI backend
  - React frontend
  - Responsive chat interface
  - Typing animation
  - Interactive financial responses

- **Clean Architecture**
  - Modular project structure
  - Separation of:
    - Embeddings
    - Search
    - LLM providers
    - API services
    - Backend routes

- **Robust Error Handling**
  - Context window management
  - Token truncation safeguards
  - API failure handling
  - Local/cloud model fallback support

---

# Tech Stack

### Backend

- Python 3.8+
- FastAPI
- Uvicorn
- Sentence Transformers
- NumPy
- Requests

### Frontend

- React
- Node.js
- Vite

### AI / Machine Learning

- Anthropic Claude
- Google Gemini
- Local Qwen (LM Studio)
- HuggingFace Sentence Transformers
- `intfloat/multilingual-e5-base`

---

# Project Structure

```text
mini-chatbot/
│
├── data/
│   ├── api_vector_db.pkl
│   ├── embedding_text_logs.json
│   └── APIs
|     └── *.json
│
├── src/
│   ├── core/
│   │   ├── embedding.py
│   │   ├── preprocessing.py
│   │   └── similarity_search.py
│   │
│   ├── llm/
│   │   ├── base_llm.py
│   │   ├── claude_llm.py
│   │   ├── gemini_llm.py
│   │   ├── qwen_llm.py
│   │   ├── reformulator.py
│   │   └── factory.py
│   │
│   ├── services/
│   │   └── assistant.py
│   │
│   ├── server.py
│   └── main.py
│
├── .env
├── .gitignore
├── requirements.txt
├── package.json
├── package-lock.json
└── README.md
```

---

# Getting Started

## 1. Prerequisites

Install the following software:

- Python **3.8+**
- Node.js **16+**
- npm
- Git

> **Network Requirement**
>
> Live financial data can only be retrieved while connected to the authorized IdealData network (Office Wi-Fi or VPN).

---

# Environment Variables

Create a `.env` file inside the project root.

```env
# Select active LLM
# Options:
# claude
# gemini
# qwen

LLM_PROVIDER=qwen

# System Configuration
# Default language fallback for API text generation
DEFAULT_LANGUAGE=tr

# API Keys
ANTHROPIC_API_KEY=your_claude_api_key
GEMINI_API_KEY=your_gemini_api_key

# IdealData API
IDEAL_API_KEY=your_ideal_api_key
```

---

# Backend Installation

Clone the repository.

```bash
git clone <repository-url>
cd mini-chatbot
```

Create a virtual environment.

```bash
python3 -m venv venv
```

Activate it.

### macOS / Linux

```bash
source venv/bin/activate
```

### Windows

```bash
venv\Scripts\activate
```

Install the required packages.

```bash
pip install -r requirements.txt
```

---

## Frontend

This repository contains **only the backend and AI assistant**.

The React frontend is maintained in a separate repository and should be set up independently.

---

# Running the Backend

Make sure your virtual environment is activated.

```bash
python -m src.main
```

Or, if you are using FastAPI directly:

```bash
uvicorn src.server.main:app --reload
```

---

# How the Assistant Works

The assistant follows the workflow below:

```text
User Question + Chat History (If Claude)
      │
      ▼
Query Reformulator (LLM)
      │
      ▼
Explicit Search Query
      │
      ▼
Sentence Embedding
      │
      ▼
Cosine Similarity Search
      │
      ▼
Top Matching API Endpoints
      │
      ▼
Selected LLM (Claude / Gemini / Local Qwen)
      │
      ▼
LLM Generates API Parameters
      │
      ▼
IdealData API Request
      │
      ▼
Financial Response
      │
      ▼
Natural Language Answer
```

---

# Using Local Models (LM Studio)

The project also supports completely local inference.

## Step 1

Download and install **LM Studio**.

## Step 2

Download your preferred model.

Example:

- Qwen 2.5
- Qwen 3
- Llama 3
- Gemma

## Step 3

Open the **Local Server** tab.

Start the OpenAI-compatible server.

By default it runs at:

```
http://localhost:1234/v1
```

## Step 4

Change your `.env` file:

```env
LLM_PROVIDER="your-choice-of-llm-model"
```

The project currently includes the following providers:

- `gemini`
- `claude`
- `qwen`

You can also use your own model by downloading it in **LM Studio** and adding a corresponding provider implementation in `src/llm/factory.py`. Once added, simply set `LLM_PROVIDER` to the name of your new provider in the `.env` file.

No additional changes to the application code are required.

---

# Supported LLM Providers

| Provider | Cloud | Local |
|----------|:-----:|:-----:|
| Claude   | ✅    | ❌     |
| Gemini   | ✅    | ❌     |
| Qwen     | ❌    | ✅     |

---

# RAG Pipeline

The Retrieval-Augmented Generation pipeline consists of:

1. User submits a financial question (alongside the chat history if using Claude).
2. **The Query Reformulator (LLM) analyzes the context and rewrites the input into a clear, standalone search query.**
3. The newly formulated query is embedded using **multilingual-e5-base**.
4. Cosine similarity retrieves the most relevant API documentation.
5. Top API endpoints are provided to the LLM as context.
6. The LLM generates the required API parameters.
7. The assistant sends the request to the IdealData API.
8. The API response is converted into a natural language explanation.

---

# Main Dependencies

Backend

```text
fastapi
uvicorn
sentence-transformers
numpy
requests
python-dotenv
anthropic
google-generativeai
openai
```

Frontend

```text
react
vite
axios
```

---

# License

This project was developed for educational and research purposes.