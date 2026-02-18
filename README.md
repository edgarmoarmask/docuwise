# DocuWise — LangChain Document Intelligence Agent

A medium-complexity LangChain project demonstrating RAG, multi-tool agents, and conversation memory.

## Architecture

```
┌─────────────────────────────────────────────────────┐
│                   USER INTERFACE                    │
│          CLI (rich) or Web API (FastAPI)             │
└──────────────────────┬──────────────────────────────┘
                       │ query
┌──────────────────────▼──────────────────────────────┐
│              REACT AGENT (LangChain)                │
│    Reasoning → Tool Selection → Action → Observe    │
│              ConversationBufferWindowMemory          │
└──────┬───────────────┬───────────────┬──────────────┘
       │               │               │
┌──────▼───────┐ ┌─────▼──────┐ ┌─────▼──────────┐
│   Search     │ │ Summarize  │ │  ExtractFacts  │
│  Documents   │ │ Documents  │ │   (numbers,    │
│  (RAG Q&A)   │ │ (overview) │ │  dates, names) │
└──────┬───────┘ └─────┬──────┘ └─────┬──────────┘
       └───────────────┴───────────────┘
                       │
┌──────────────────────▼──────────────────────────────┐
│              CHROMA VECTOR STORE                    │
│  HuggingFace Embeddings (all-MiniLM-L6-v2)         │
│  RecursiveCharacterTextSplitter (1000/150)          │
└──────────────────────┬──────────────────────────────┘
                       │ documents
┌──────────────────────▼──────────────────────────────┐
│            DOCUMENT INGESTION                       │
│         PyPDFLoader / TextLoader                    │
│         PDF, TXT, Markdown support                  │
└─────────────────────────────────────────────────────┘
```

## LangChain Components Used

| Component | Purpose |
|-----------|---------|
| `ChatAnthropic` | LLM backbone (claude-sonnet) |
| `create_react_agent` | ReAct reasoning loop |
| `AgentExecutor` | Runs the agent with tool calls |
| `RetrievalQA` | RAG chain for each tool |
| `Chroma` | Vector database |
| `HuggingFaceEmbeddings` | Local embeddings (no API needed) |
| `RecursiveCharacterTextSplitter` | Smart document chunking |
| `ConversationBufferWindowMemory` | 6-turn conversation memory |
| `PyPDFLoader / TextLoader` | Document ingestion |
| `PromptTemplate` | Custom prompts per tool |

## Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set API key
export ANTHROPIC_API_KEY=sk-ant-...

# 3a. Run CLI
cd src && python cli.py

# 3b. Run API server
cd src && uvicorn api:app --reload --port 8000
```

## Usage (CLI)

```
/sample tech       → Load quantum computing sample doc
/sample climate    → Load climate report sample
/load report.pdf   → Load your own PDF
/tools             → Show agent tools
/clear             → Clear conversation memory
```

Then ask naturally:
- "Summarize the main findings"
- "What statistics are mentioned?"
- "Extract key dates and numbers"
- "What challenges does the report highlight?"

## Usage (API)

```bash
# Load sample
curl -X POST http://localhost:8000/load-sample

# Ask a question
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "What are the key findings?"}'

# Upload your own doc
curl -X POST http://localhost:8000/upload \
  -F "file=@report.pdf"
```

## Key Design Decisions

**Why 3 separate tools instead of 1?**
The ReAct agent learns to choose based on query type:
- Specific question → `SearchDocuments`
- "Tell me about X" → `SummarizeDocuments`
- "What numbers/dates?" → `ExtractKeyFacts`

**Why `ConversationBufferWindowMemory(k=6)`?**
Keeps 6 exchanges in context — enough for multi-turn dialog without bloating the prompt.

**Why `sentence-transformers` for embeddings?**
Runs locally, no embedding API cost, fast, good quality for document retrieval.

## Project Structure

```
docuwise/
├── src/
│   ├── agent.py        # Core: DocumentStore, tools, agent builder
│   ├── cli.py          # Interactive CLI with rich UI
│   └── api.py          # FastAPI REST server
├── tests/
│   └── test_agent.py   # Unit + integration tests
├── data/
│   └── chroma_db/      # Persisted vector store (auto-created)
└── requirements.txt
```
