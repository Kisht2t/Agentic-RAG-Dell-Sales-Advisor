# Agentic RAG — Dell Laptop Sales Advisor

An **Agentic RAG (Retrieval-Augmented Generation)** system that acts as an AI-powered Dell laptop salesperson. Given a customer's requirements (CPU, RAM, storage, use case), the agent intelligently retrieves relevant product specs from Dell's website and generates personalized recommendations.

Built with **LangGraph** and **LlamaIndex**, benchmarked across 8 LLM/framework combinations.

---

## What This Project Does

The agent simulates a Dell product advisor by:
1. **Deciding** whether a customer query needs product retrieval or can be answered directly
2. **Retrieving** relevant chunks from a ChromaDB / in-memory vector store (scraped from live Dell product pages)
3. **Grading** retrieved documents for relevance to the customer's specs
4. **Generating** a concise, grounded recommendation — or **rewriting** the query and retrying

**Data Sources (4 Dell product pages):**
| Model | URL |
|---|---|
| Inspiron 14 2-in-1 (7440) | dell.com/inspiron-14-7440-2-in-1-laptop |
| Latitude 5450 | dell.com/latitude-14-5450-laptop |
| Latitude 7450 2-in-1 | dell.com/latitude-14-7450-2-in-1-laptop |
| XPS 14 (9440) | dell.com/xps-14-9440-laptop |

---

## Architecture

```
Customer Query
      │
      ▼
 ┌─────────┐    No tool call    ┌─────┐
 │  Agent  │ ─────────────────► │ END │
 └─────────┘                    └─────┘
      │ Tool call
      ▼
 ┌──────────┐
 │ Retrieve │  (ChromaDB / InMemoryVectorStore / LlamaIndex)
 └──────────┘
      │
      ▼
 ┌────────────────┐
 │ Grade Documents│
 └────────────────┘
      │               │
   Relevant       Not Relevant
      │               │
      ▼               ▼
 ┌──────────┐    ┌─────────┐
 │ Generate │    │ Rewrite │──► Agent (retry)
 └──────────┘    └─────────┘
      │
      ▼
 Recommendation
```

---

## Experiments

| # | Framework | LLM | Embeddings | Notes |
|---|-----------|-----|------------|-------|
| Reference | LangChain + LangGraph | OpenAI GPT-4o-mini | OpenAI Embeddings | Baseline implementation |
| 1 | LangChain + LangGraph | Ollama LLaMA 3.2 3B (local) | HuggingFace `BAAI/bge-small-en-v1.5` | No native tool binding; ToolNode workaround |
| 2 | LangChain + LangGraph | Replicate LLaMA 70B + OpenAI GPT-4o (tool routing) | HuggingFace `BAAI/bge-small-en-v1.5` | Retry counter; hybrid model routing |
| 3 | LangChain + LangGraph | OpenAI GPT-4o-mini | OpenAI `text-embedding-3-small` | Rewrite counter cap at 2; most accurate |
| 4 | LlamaIndex | Ollama LLaMA 3.2 3B (local) | HuggingFace `BAAI/bge-small-en-v1.5` | `RetrieverQueryEngine` — no explicit graph |
| 5 | LlamaIndex | Replicate LLaMA 70B | HuggingFace `BAAI/bge-small-en-v1.5` | `ReActAgent` with `QueryEngineTool` |
| 6 | LangChain + LangGraph | *(see notebook)* | *(see notebook)* | — |
| 7 | LlamaIndex | *(see notebook)* | *(see notebook)* | — |
| 8 | LangChain + LangGraph | *(see notebook)* | *(see notebook)* | — |

Each experiment runs the same 6 customer prompts:
1. *"I want a Dell computer for travel that has Intel® Core™ 7 150U"*
2. *"I want a Dell computer that has Intel® Core™ Ultra 5 135U vPro® and 512 GB SSD"*
3. *"I want a Dell computer that has Intel® Core™ Ultra 7 155U and 512 GB SSD"*
4. *"I want a Dell computer that has Intel® Core™ Ultra 7 165U vPro® and 1 TB SSD"*
5. *"I want a Dell XPS computer"*
6. *"I want a Dell XPS computer Intel® Core™ Ultra 7 165U vPro® and 1 TB SSD"*

---

## Project Structure

```
.
├── source-code/
│   ├── Dell-langgraph_agentic_rag.ipynb   # Reference: LangGraph + OpenAI GPT-4o-mini
│   ├── Experiment 1.ipynb                 # LangGraph + Ollama LLaMA 3.2 3B
│   ├── Experiment2.ipynb                  # LangGraph + Replicate LLaMA 70B (hybrid)
│   ├── Experiment 3.ipynb                 # LangGraph + OpenAI GPT-4o-mini (text-embedding-3-small)
│   ├── Experiment 4.ipynb                 # LlamaIndex + Ollama LLaMA 3.2 3B
│   ├── Experiment 5.ipynb                 # LlamaIndex + Replicate LLaMA 70B (ReActAgent)
│   ├── Experiment 6.ipynb
│   ├── Experiment_7.ipynb
│   └── Experiment 8.ipynb
├── Comparative Analysis Report.pdf        # Full written analysis of all experiments
├── Comparative Analysis Report.docx
├── Bonus_Assignment_3 - Instructions.pdf  # Assignment brief
├── requirements.txt
└── README.md
```

---

## Tech Stack

| Category | Libraries |
|----------|-----------|
| Orchestration | `langgraph`, `langchain`, `llama-index` |
| LLMs | `langchain-openai` (GPT-4o-mini), `langchain-ollama` / `llama-index-llms-ollama` (LLaMA 3.2 3B), `replicate` / `llama-index-llms-replicate` (LLaMA 70B) |
| Embeddings | `sentence-transformers` (BAAI/bge-small-en-v1.5), `langchain-openai` / `llama-index-embeddings-huggingface` |
| Vector Stores | `chromadb`, `langchain_core.vectorstores.InMemoryVectorStore`, `llama-index` VectorStoreIndex |
| Web Scraping | `langchain-community` WebBaseLoader, `llama-index-readers-web` SimpleWebPageReader |
| Prompts | `langchainhub` (`rlm/rag-prompt`) |

---

## Setup & Running

### Prerequisites
- Python 3.10+
- [Ollama](https://ollama.com/) installed and running locally with `llama3.2:3b` pulled (for local experiments)
- OpenAI API key (for reference notebook + Experiments 3, 6)
- Replicate API token (for Experiments 2, 5)

### Install dependencies
```bash
pip install -r requirements.txt
```

### Pull Ollama model (for local experiments)
```bash
ollama pull llama3.2:3b
```

### Set environment variables
```bash
export OPENAI_API_KEY="your-key-here"
export REPLICATE_API_TOKEN="your-token-here"
```

### Run
```bash
jupyter notebook
```
Open any notebook in `source-code/` and run top to bottom.

---

## Key Findings

- **GPT-4o-mini** (Exp 3) delivers the best recommendation accuracy — correctly handles spec-specific queries and uses a rewrite counter to avoid infinite retry loops
- **Ollama LLaMA 3.2 3B** (Exp 1, 4) lacks native tool-calling support; workarounds via `ToolNode` and `RetrieverQueryEngine` work but produce lower-quality recommendations
- **Replicate LLaMA 70B** (Exp 2, 5) is more capable than 3B but occasionally struggles with exact Intel CPU string matching, leading to partial answers
- **LlamaIndex ReActAgent** (Exp 5) avoids hallucination more reliably — it explicitly states when a configuration is not found rather than fabricating specs
- Broad/general queries (e.g., *"I want a Dell XPS"*) are handled well across all models; spec-heavy queries (exact CPU + SSD combos) benefit most from GPT-4o-mini

---

## Author

**Kishith** · [GitHub](https://github.com/Kisht2t)
