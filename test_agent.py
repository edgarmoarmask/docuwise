"""
DocuWise Tests — Unit & integration tests
Run: pytest tests/ -v
"""

import pytest
from unittest.mock import patch, MagicMock
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../src"))


# ── Document Store Tests ──────────────────────────────────────────────────────

class TestDocumentStore:
    """Test the vector store and document ingestion."""

    def test_ingest_text_returns_chunk_count(self, tmp_path):
        """Ingesting text should return the number of chunks created."""
        from agent import DocumentStore

        store = DocumentStore(persist_dir=str(tmp_path / "chroma"))

        # Mock the embeddings and chroma to avoid real calls
        with patch("agent.HuggingFaceEmbeddings") as mock_emb, \
             patch("agent.Chroma") as mock_chroma:

            mock_emb.return_value = MagicMock()
            mock_chroma.from_documents.return_value = MagicMock()

            store.embeddings = MagicMock()
            store.vectorstore = None

            # Patch Chroma.from_documents
            with patch("agent.Chroma.from_documents") as mock_from_docs:
                mock_vs = MagicMock()
                mock_from_docs.return_value = mock_vs

                count = store.ingest_text("Hello world. " * 100, "test_doc.txt")

                assert isinstance(count, int)
                assert count >= 1
                mock_from_docs.assert_called_once()

    def test_get_retriever_raises_without_documents(self, tmp_path):
        """Should raise RuntimeError if no documents are loaded."""
        from agent import DocumentStore

        store = DocumentStore(persist_dir=str(tmp_path / "chroma"))
        store.vectorstore = None

        with pytest.raises(RuntimeError, match="No documents ingested"):
            store.get_retriever()

    def test_unsupported_file_type_raises(self, tmp_path):
        """Should raise ValueError for unsupported file types."""
        from agent import DocumentStore

        store = DocumentStore(persist_dir=str(tmp_path / "chroma"))
        dummy_file = tmp_path / "data.csv"
        dummy_file.write_text("col1,col2\n1,2")

        with pytest.raises(ValueError, match="Unsupported file type"):
            store.ingest(str(dummy_file))

    def test_text_splitter_creates_chunks(self):
        """Large text should be split into multiple chunks."""
        from agent import DocumentStore
        from langchain_core.documents import Document

        store = DocumentStore.__new__(DocumentStore)
        from langchain_text_splitters import RecursiveCharacterTextSplitter
        store.splitter = RecursiveCharacterTextSplitter(
            chunk_size=100, chunk_overlap=20
        )

        long_text = "This is a test sentence. " * 50
        doc = Document(page_content=long_text)
        chunks = store.splitter.split_documents([doc])

        assert len(chunks) > 1


# ── Tool Tests ────────────────────────────────────────────────────────────────

class TestTools:
    """Test individual agent tools."""

    def test_tools_list_has_three_tools(self):
        """Should return exactly 3 tools."""
        from agent import build_tools, DocumentStore

        mock_store = MagicMock(spec=DocumentStore)
        mock_store.get_retriever.return_value = MagicMock()
        mock_llm = MagicMock()

        with patch("agent.RetrievalQA.from_chain_type") as mock_qa:
            mock_qa.return_value = MagicMock()
            tools = build_tools(mock_store, mock_llm)

        assert len(tools) == 3

    def test_tool_names_are_correct(self):
        """Tool names must match expected values."""
        from agent import build_tools, DocumentStore

        mock_store = MagicMock(spec=DocumentStore)
        mock_store.get_retriever.return_value = MagicMock()
        mock_llm = MagicMock()

        with patch("agent.RetrievalQA.from_chain_type") as mock_qa:
            mock_qa.return_value = MagicMock()
            tools = build_tools(mock_store, mock_llm)

        names = {t.name for t in tools}
        assert "SearchDocuments" in names
        assert "SummarizeDocuments" in names
        assert "ExtractKeyFacts" in names


# ── Agent Prompt Tests ────────────────────────────────────────────────────────

class TestAgentPrompt:
    """Validate the agent prompt template."""

    def test_prompt_has_required_variables(self):
        """Agent prompt must contain all required input variables."""
        from agent import AGENT_PROMPT

        required = {"tools", "tool_names", "chat_history", "input", "agent_scratchpad"}
        variables = set(AGENT_PROMPT.input_variables)

        assert required.issubset(variables), f"Missing: {required - variables}"


# ── API Tests ─────────────────────────────────────────────────────────────────

class TestAPI:
    """Test FastAPI endpoints."""

    @pytest.fixture
    def client(self):
        from fastapi.testclient import TestClient
        import api
        return TestClient(api.app)

    def test_status_endpoint_returns_200(self, client):
        resp = client.get("/status")
        assert resp.status_code == 200
        data = resp.json()
        assert "docs_loaded" in data
        assert "ready" in data

    def test_status_not_ready_initially(self, client):
        import api
        api.agent_executor = None
        api.loaded_docs = []
        resp = client.get("/status")
        assert resp.json()["ready"] is False

    def test_chat_without_documents_returns_400(self, client):
        import api
        api.agent_executor = None
        resp = client.post("/chat", json={"message": "Hello"})
        assert resp.status_code == 400

    def test_upload_rejects_invalid_file_type(self, client):
        resp = client.post(
            "/upload",
            files={"file": ("data.csv", b"a,b,c", "text/csv")},
        )
        assert resp.status_code == 400

    def test_reset_clears_state(self, client):
        import api
        api.loaded_docs = ["doc1.pdf", "doc2.txt"]
        api.agent_executor = MagicMock()

        resp = client.delete("/reset")
        assert resp.status_code == 200
        assert api.loaded_docs == []
        assert api.agent_executor is None
