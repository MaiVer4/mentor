# Mentor-IA: Advanced RAG System for Theme Park Operations

Mentor-IA is an enterprise-grade Retrieval-Augmented Generation (RAG) system designed to index, search, and answer complex operational and technical questions about the **Territorio de Niños** theme park. 

The system integrates a multi-layered semantic parser, hybrid sparse/dense retrievers, reciprocal rank fusion (RRF), cross-encoder re-ranking, and advanced context optimization to deliver precise, hallucination-free responses based strictly on Notion documentation.

---

## 1. System Architecture

```mermaid
graph TD
    subgraph Ingestion Pipeline
        Notion[Notion Connector] --> Parser[Semantic HTML Parser]
        Parser --> Enricher[Document Enricher & Metadata Overrides]
        Enricher --> Chunker[Smart Chunker - 400 Tokens]
        Chunker --> DB[(ChromaDB Vector Store)]
    end

    subgraph Retrieval & Scoring Engine
        Query[User Query] --> Processor[Query Processor & Glossary Expansion]
        Processor --> MultiQuery[Multi-Query Alternative Generator]
        Processor --> HyDE[HyDE Document Snippet]
        Processor --> SelfQuery[Self-Query Metadata Parser]
        
        MultiQuery --> Dense[Dense Vector Retriever]
        HyDE --> Dense
        Query --> Sparse[BM25 Sparse Retriever]
        
        Dense --> RRF[Reciprocal Rank Fusion]
        Sparse --> RRF
        
        RRF --> Filters[Progressive Filter Relaxation]
        Filters --> Ranker[Context Ranker: Heading Boost & Noise Penalty]
        Ranker --> Reranker[Cross-Encoder Reranker]
        Reranker --> Expansion[Window Context Expansion]
        Expansion --> Jaccard[Fuzzy Jaccard Deduplication]
    end

    subgraph LLM Generation
        Jaccard --> Builder[Prompt Builder & Context Normalization]
        Builder --> LLM[OpenRouter GPT-4o-mini]
        LLM --> Response[Strict Cited Response]
    end
```

---

## 2. Key Retrieval Quality Enhancements

### A. Window Context Expansion (Sentence Window Retrieval)
To prevent information loss and logical path truncation, the retrieval engine implements **Context Window Expansion** after re-ranking. For each retrieved chunk, it queries ChromaDB for the immediate preceding and succeeding chunks (`chunk_index - 1` and `chunk_index + 1` from the same `document_id`) and consolidates them.
* **Why**: Notion lists (like requirements lists) are often split across chunk boundaries. This mechanism guarantees that if a section header is retrieved, all its underlying list requirements (e.g., control actions for Module M04) are brought in as a single continuous block.

### B. 4-Stage Progressive Filter Relaxation
Hard database-level filters can cause total query dropouts if the LLM Self-Query module hallucinates metadata constraints. The search engine resolves this through a progressive relaxation pipeline:
1. **Exact Match**: Applies filters with alias expansion.
2. **Glossary Synonyms**: Uses a bidirectional glossary to map query synonyms.
3. **Drop Secondary Constraints**: Drops secondary section filters, preserving only `actor`, `rf`, and `rnf`.
4. **Low-Chunk Merging (Fail-Open)**: If the filtered candidate pool contains less than 3 chunks, the system merges unfiltered candidates into the pool, preserving recall while keeping exact matches at the top.

### C. Notion Title Extraction & Metadata Overrides
* Notion `child_page` titles are extracted directly from block properties, removing structural noise (like `"child_page"` and `"paragraph"`) from logical breadcrumbs.
* During ingestion, documents containing core technical concepts (architecture, technologies, PostgreSQL) are semantically overridden to ensure they hit the `seccion: "arquitectura"` or `seccion: "base de datos"` filters.

### D. Advanced Scoring (Heading Boost & Noise Penalization)
* **Heading Overlap**: Applies a `+30.0` score boost if query tokens match the document headings, and `+15.0` for partial matches.
* **Noise Penalization**: Applies a `-35.0` penalty to administrative, template, or index pages unless those terms are explicitly queried, filtering out document noise.

### E. Fuzzy Jaccard Deduplication
Replaces exact-string duplicate checks with a token-level Jaccard similarity validator (70% threshold) to discard overlapping paragraphs and near-duplicates from the Top-K.

---

## 3. Installation & Setup

### Prerequisites
* Python 3.10 or higher
* WSL2 (Ubuntu) is highly recommended for running ChromaDB persistence safely without NTFS locks.

### Setup Steps
1. **Clone the Repository** and navigate to the project directory:
   ```bash
   cd /mnt/c/Users/veram/OneDrive/Escritorio/mentor
   ```
2. **Create and Activate a Virtual Environment**:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```
3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
4. **Configure Environment Variables**:
   Create a `.env` file in the root directory:
   ```env
   OPENROUTER_API_KEY=your-openrouter-key-here
   NOTION_API_KEY=your-notion-key-here
   NOTION_DATABASE_ID=your-notion-database-id-here
   ```

---

## 4. Execution & Indexing

To run indexing and sync Notion documents to the ChromaDB vector store:
```bash
python3 -m app.main reindex
```
This script will clean existing caches, extract Notion pages, parse semantic layouts, enrich metadata, segment text blocks using the Smart Chunker, generate embeddings, and persist them in `storage/chroma/`.

---

## 5. Evaluation & Testing

The system provides dual verification paths to guarantee RAG precision and prevent hallucinations.

### A. E2E Validation Test Suite
Executes a suite of 22 target domain queries covering Roles, Architecture, Database details, and Robustez (non-existent entities):
```bash
./run_rag_tests.sh
```
* **Output**: Writes comprehensive traces and LLM responses to `resultados_pruebas_rag.txt`.
* **Validation Criteria**: Robustness queries (e.g. cloud provider, Kubernetes version) must return exactly:
  `"No encontré información suficiente en la documentación para responder esta pregunta."`

### B. Metric Benchmark
Runs metric evaluation against the synthetic ground-truth dataset (`theme_park_roles`) to measure Precision, Recall, F1, MRR, and NDCG:
```bash
# Verify metrics engine logic (dry-run)
python3 -m app.main benchmark --dry-run

# Run benchmark query matching
python3 -m app.main benchmark
```
* **Output**: Generates `storage/evaluation_report.json` with aggregate and per-query latency and retrieval statistics.
