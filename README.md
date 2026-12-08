# PDF RAG Assistant

A lightweight, full-stack **Retrieval-Augmented Generation (RAG)** assistant built with Node.js, Express, local Hugging Face embeddings, and Groq. Upload PDFs into `docs/`, index them page-by-page into a modular cosine-similarity vector store, and query them through a single-page chat UI with clickable inline `[filename, p. X]` citations.

![App Screenshot](docs/screenshot.png)

## Architecture & Tech Stack

- **Backend**: Node.js (ESM), Express.js, `dotenv`, `multer` (multi-PDF upload up to 20MB/file)
- **PDF Extraction**: `pdfjs-dist` (extracts text page-by-page to preserve exact page numbers)
- **Chunking**: `@langchain/textsplitters` (`RecursiveCharacterTextSplitter` only)
- **Local Embeddings**: `@huggingface/transformers` (`Xenova/all-MiniLM-L6-v2`, 384-dim, mean-pooled & L2-normalized — runs 100% locally with zero embedding API cost)
- **Hybrid Search & Vector Store**: Modular JSON store (`data/vectors.json`) in `src/vectorStore.js` combining dense cosine similarity with a zero-dependency JavaScript BM25 scorer (designed to swap cleanly to MongoDB Atlas Vector Search)
- **LLM Generation**: Groq (`openai/gpt-oss-120b` via Groq's OpenAI-compatible API; configurable via `GROQ_MODEL`)
- **Frontend**: Vanilla HTML/CSS/JS single-page chat UI (`public/index.html`) with in-browser PDF upload

## Key RAG Features

- **Page-Aware Chunking**: Splits PDFs per page (`chunkSize: 1000`, `chunkOverlap: 150`) and stores `{ id, text, embedding, metadata: { file, page } }` so every chunk retains its exact source page.
- **Hybrid Search (Vector + BM25)**: Combines dense cosine similarity (`0.7`) with normalized Okapi BM25 keyword scores (`0.3`) and returns the top `8` chunks with `score`, `vectorScore`, and `bm25Score`.
- **Hallucination Control**: Checks the highest dense cosine similarity across all chunks first; if `< 0.35`, returns `"I couldn't find the answer in the uploaded PDFs."` immediately without calling the LLM.
- **In-Browser PDF Upload**: Upload one or more `.pdf` files directly from the UI via `POST /api/upload` (20MB limit per file), saving to `docs/` and automatically re-indexing.
- **Strict Grounding & Citations**: Instructs the model to answer strictly from retrieved context and cite claims inline as `[filename, p. X]`. Clicking any citation badge in the UI scrolls to and highlights the matching source card and excerpt.

## Evaluation Results

Evaluated against *Attention Is All You Need* (`1706.03762v7.pdf`) and *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (`2005.11401v4.pdf`) using `npm run eval` (8 in-scope + 3 out-of-scope queries):

| Metric | Baseline (`700/100`, `topK=4`) | Tuned (`1000/150`, `topK=8`) |
| :--- | :---: | :---: |
| **In-Scope Retrieval Hit Rate** | 62.5% | **87.5%** |
| **Out-of-Scope Rejection Rate** | 100.0% | **100.0%** |

## Project Structure

```text
pdf-rag-assistant/
├── docs/                  # Drop .pdf files here
├── data/                  # Stores generated vectors.json (gitignored)
├── src/
│   ├── ingest.js          # Page-by-page PDF extraction, 1000/150 splitting, local embedding
│   ├── vectorStore.js     # Modular save/load + dense cosine & BM25 hybrid search
│   ├── retrieve.js        # Local query embedding + hybrid retrieval (dense floor >= 0.35)
│   ├── generate.js        # Strict grounding prompt + Groq chat completion
│   ├── eval.js            # In-scope Hit Rate & out-of-scope Rejection Rate evaluator
│   └── server.js          # Express server (/public, /api/status, /api/upload, /api/ingest, /api/ask)
├── public/
│   └── index.html         # Single-page chat UI with clickable citations & source scores
├── .env.example
└── package.json
```

## Setup & Usage

1. **Install dependencies**:
   ```bash
   npm install
   ```

2. **Configure environment**:
   ```bash
   cp .env.example .env
   ```
   Set your free Groq API key (and optional model override) in `.env`:
   ```env
   GROQ_API_KEY=your_groq_api_key
   GROQ_MODEL=openai/gpt-oss-120b
   PORT=3000
   ```

3. **Add PDFs & run ingestion**:
   Place `.pdf` files in `docs/` and build the local vector index (downloads `Xenova/all-MiniLM-L6-v2` on first run):
   ```bash
   npm run ingest
   ```

4. **Start the web app**:
   ```bash
   npm start
   ```
   Open [http://localhost:3000](http://localhost:3000).

5. **Run evaluation**:
   ```bash
   npm run eval
   ```
