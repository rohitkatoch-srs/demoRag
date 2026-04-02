# RAG_JS_App

A Retrieval-Augmented Generation (RAG) chatbot built with Node.js that enables interactive Q&A over PDF documents. It combines Google Gemini for embeddings and language generation with Pinecone as the vector database.

## How It Works

```
PDF Document
    ↓
Text Chunking (1000 chars / 200 overlap)
    ↓
Google Gemini Embeddings (gemini-embedding-001, 768 dims)
    ↓
Pinecone Vector Store
    ↑
User Question → Query Rewriting → Embed → Semantic Search → Gemini Answer
```

**Indexing phase** (run once): Loads a PDF, splits it into overlapping chunks, embeds each chunk, and upserts them into Pinecone.

**Query phase** (interactive): For each question, the system rewrites it into a standalone query (using chat history for context), retrieves the top-10 most relevant chunks from Pinecone, then feeds them as context to Gemini to generate a grounded answer.

## Tech Stack

| Library | Role |
|---|---|
| `@google/genai` | Google Gemini API client |
| `@langchain/google-genai` | LangChain embeddings integration |
| `@langchain/community` | PDF loader |
| `@langchain/textsplitters` | Text chunking |
| `@pinecone-database/pinecone` | Vector DB client |
| `readline-sync` | Interactive CLI |
| `dotenv` | Environment config |

## Prerequisites

- Node.js v18+
- A [Google AI Studio](https://aistudio.google.com/) API key (Gemini)
- A [Pinecone](https://www.pinecone.io/) account and index (dimension: 768, metric: cosine)

## Setup

**1. Install dependencies**
```bash
npm install
```

**2. Configure environment variables**

Create a `.env` file in the project root:
```env
GEMINI_API_KEY=your_google_gemini_api_key
PINECONE_API_KEY=your_pinecone_api_key
PINECONE_ENVIRONMENT=us-east-1
PINECONE_INDEX_NAME=your_index_name
PINECONE_INDEX_HOST=https://your-index-host.pinecone.io
```

**3. Add your PDF**

Place your PDF in the project root. Update the filename in `index.js` if it differs from `dsa.pdf`.

## Usage

### Step 1 — Index your PDF (run once)

```bash
node index.js
```

This loads the PDF, chunks and embeds it, and uploads all vectors to Pinecone. Progress is logged per batch.

### Step 2 — Start the chatbot

```bash
node query2.js
```

You'll get an interactive prompt:
```
Ask me anything --> What is binary search?

🔍 Rewritten query: Explain the binary search algorithm
✅ Query embedded — dimension: 768
✅ Found 10 relevant chunks
🤖 Answer: Binary search is a divide-and-conquer algorithm...
```

Type your follow-up questions to continue the conversation. The system maintains chat history for multi-turn Q&A.

## Project Structure

```
RAG_JS_App/
├── index.js              # Index PDF into Pinecone (primary)
├── index2.js             # Alternative indexer using PineconeStore
├── query2.js             # Main chatbot (gemini-2.0-flash-lite)
├── query.js              # Alternative chatbot (gemini-2.0-flash)
├── test.js               # Quick embedding test
├── testpinecone.js       # End-to-end pipeline test
├── testquota.js          # Model quota diagnostics
├── listallmodelsllm.js   # List available Gemini models
├── dsa.pdf               # Sample document (Data Structures & Algorithms)
└── .env                  # API keys and config (do not commit)
```

## Key Design Choices

- **Query rewriting**: Before embedding, each question is rephrased into a standalone query using conversation history. This makes follow-up questions like "explain more" work correctly.
- **Top-10 retrieval**: Returns 10 chunks per query to maximize relevant context coverage.
- **Context-only answers**: Gemini is instructed to answer strictly from retrieved context, reducing hallucination.
- **Two query scripts**: `query2.js` uses `gemini-2.0-flash-lite` (separate quota pool) as a fallback when `gemini-2.0-flash` rate limits are hit.

## Notes

- Do not commit your `.env` file — it contains sensitive API keys.
- The Pinecone index must be created manually with **768 dimensions** and **cosine** metric before indexing.
- Chat history resets when the process exits. There is no session persistence between runs.
