"""
DocuWise Agent — LangChain-powered Document Intelligence System
=============================================================
Architecture:
  - RAG (Retrieval-Augmented Generation) via Chroma vectorstore
  - Multi-tool ReAct agent with memory
  - Conversation buffer for follow-up questions
  - Custom tools: doc search, summarizer, key-facts extractor
"""

from langchain_anthropic import ChatAnthropic
from langchain.agents import AgentExecutor, create_react_agent
from langchain.tools import Tool
from langchain.memory import ConversationBufferWindowMemory
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_core.documents import Document

from typing import List, Optional
import os


# ── LLM Setup ───────────────────────────────────────────────────────────────

def get_llm() -> ChatAnthropic:
    return ChatAnthropic(
        model="claude-sonnet-4-20250514",
        anthropic_api_key=os.environ["ANTHROPIC_API_KEY"],
        temperature=0.2,
    )


# ── Vector Store ─────────────────────────────────────────────────────────────

class DocumentStore:
    """Manages document ingestion and vector retrieval."""

    def __init__(self, persist_dir: str = "./data/chroma_db"):
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        self.persist_dir = persist_dir
        self.vectorstore: Optional[Chroma] = None
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=150,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def ingest(self, file_path: str) -> int:
        """Load, split, and embed a document. Returns chunk count."""
        ext = os.path.splitext(file_path)[1].lower()

        if ext == ".pdf":
            loader = PyPDFLoader(file_path)
        elif ext in (".txt", ".md"):
            loader = TextLoader(file_path)
        else:
            raise ValueError(f"Unsupported file type: {ext}")

        raw_docs = loader.load()
        chunks = self.splitter.split_documents(raw_docs)

        # Tag each chunk with source metadata
        for chunk in chunks:
            chunk.metadata["source_file"] = os.path.basename(file_path)

        if self.vectorstore is None:
            self.vectorstore = Chroma.from_documents(
                chunks, self.embeddings, persist_directory=self.persist_dir
            )
        else:
            self.vectorstore.add_documents(chunks)

        self.vectorstore.persist()
        return len(chunks)

    def ingest_text(self, text: str, source_name: str = "manual_input") -> int:
        """Ingest raw text directly (for demo/testing)."""
        doc = Document(page_content=text, metadata={"source_file": source_name})
        chunks = self.splitter.split_documents([doc])

        if self.vectorstore is None:
            self.vectorstore = Chroma.from_documents(
                chunks, self.embeddings, persist_directory=self.persist_dir
            )
        else:
            self.vectorstore.add_documents(chunks)

        return len(chunks)

    def get_retriever(self, k: int = 4):
        if self.vectorstore is None:
            raise RuntimeError("No documents ingested yet.")
        return self.vectorstore.as_retriever(search_kwargs={"k": k})


# ── Tools ────────────────────────────────────────────────────────────────────

def build_tools(doc_store: DocumentStore, llm: ChatAnthropic) -> List[Tool]:
    """Create the agent's tool belt."""

    # Tool 1: Semantic document search + answer
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=doc_store.get_retriever(k=4),
        return_source_documents=False,
        chain_type_kwargs={
            "prompt": PromptTemplate(
                input_variables=["context", "question"],
                template=(
                    "Use the following document excerpts to answer the question.\n"
                    "If unsure, say so — don't hallucinate.\n\n"
                    "Context:\n{context}\n\n"
                    "Question: {question}\n"
                    "Answer:"
                ),
            )
        },
    )

    def search_documents(query: str) -> str:
        result = qa_chain.invoke({"query": query})
        return result["result"]

    # Tool 2: Document summarizer
    summarize_prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=(
            "Summarize the following document content into clear bullet points.\n"
            "Focus on: main topics, key findings, important facts.\n\n"
            "Content:\n{context}\n\n"
            "Request: {question}\n"
            "Summary:"
        ),
    )
    summary_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=doc_store.get_retriever(k=6),
        chain_type_kwargs={"prompt": summarize_prompt},
    )

    def summarize_documents(topic: str) -> str:
        result = summary_chain.invoke({"query": f"Summarize the document about: {topic}"})
        return result["result"]

    # Tool 3: Key facts extractor
    facts_prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=(
            "Extract the most important facts, numbers, dates, and named entities "
            "from the documents related to the query.\n"
            "Format as a numbered list.\n\n"
            "Documents:\n{context}\n\n"
            "Query: {question}\n"
            "Key Facts:"
        ),
    )
    facts_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=doc_store.get_retriever(k=5),
        chain_type_kwargs={"prompt": facts_prompt},
    )

    def extract_key_facts(topic: str) -> str:
        result = facts_chain.invoke({"query": topic})
        return result["result"]

    return [
        Tool(
            name="SearchDocuments",
            func=search_documents,
            description=(
                "Search the uploaded documents and answer questions about their content. "
                "Input: a specific question. Use this for targeted Q&A."
            ),
        ),
        Tool(
            name="SummarizeDocuments",
            func=summarize_documents,
            description=(
                "Summarize the main content of the documents on a topic. "
                "Input: a topic or 'all documents'. Use this for overviews."
            ),
        ),
        Tool(
            name="ExtractKeyFacts",
            func=extract_key_facts,
            description=(
                "Extract key facts, numbers, dates, and entities from documents. "
                "Input: a topic to focus on. Use this for fact-finding."
            ),
        ),
    ]


# ── Agent ────────────────────────────────────────────────────────────────────

AGENT_PROMPT = PromptTemplate.from_template("""
You are DocuWise, an intelligent document analysis assistant.
You help users understand, query, and extract insights from their documents.

You have access to these tools:
{tools}

Tool names: {tool_names}

Instructions:
- Always think step-by-step before acting
- Choose the most appropriate tool for each task
- If a question requires multiple tools, use them sequentially
- Always cite what you found and be honest about uncertainty
- Be concise but thorough

Conversation History:
{chat_history}

User: {input}

{agent_scratchpad}
""")


def build_agent(doc_store: DocumentStore) -> AgentExecutor:
    """Assemble the full ReAct agent with memory."""
    llm = get_llm()
    tools = build_tools(doc_store, llm)

    memory = ConversationBufferWindowMemory(
        memory_key="chat_history",
        k=6,  # Remember last 6 exchanges
        return_messages=False,
    )

    agent = create_react_agent(llm=llm, tools=tools, prompt=AGENT_PROMPT)

    return AgentExecutor(
        agent=agent,
        tools=tools,
        memory=memory,
        verbose=True,
        max_iterations=5,
        handle_parsing_errors=True,
        return_intermediate_steps=False,
    )
