# CRAG — Corrective Retrieval-Augmented Generation

An implementation of **Corrective RAG (CRAG)**, exploring and reproducing the ideas from the paper *[Corrective Retrieval Augmented Generation](https://arxiv.org/abs/2401.15884)*. CRAG improves on vanilla RAG by adding a lightweight **retrieval evaluator** that grades retrieved documents and triggers different correction strategies — internal knowledge refinement, external web search, or both — depending on how relevant the retrieved context actually is.

This repo builds the pipeline up notebook-by-notebook: baseline RAG → retrieval evaluation → knowledge refinement → query rewriting + web search → the full ambiguous-case pipeline that combines everything.

---

## Why CRAG?

Standard RAG blindly trusts whatever the retriever returns. If the retrieved documents are irrelevant or only partially relevant, the LLM still generates an answer from them — producing confident, ungrounded, or wrong output.

CRAG fixes this by asking, for every retrieval: **"Is this actually relevant to the query?"** and reacting accordingly:

| Evaluator verdict | What happens |
|---|---|
| **Correct** | Retrieved docs are relevant → refine them (strip out noise) and use as internal knowledge |
| **Incorrect** | Retrieved docs are irrelevant → discard them, rewrite the query, and search the web instead |
| **Ambiguous** | Docs are partially relevant → refine internal knowledge **and** supplement with web search |

---

## Architecture

The diagram below reproduces the CRAG pipeline from the paper (Figure 2) as implemented in this repo.

```mermaid
flowchart TB
    subgraph RET["🔍 Retrieval"]
        Q["Query x:<br/>'Who was the screenwriter for<br/>Death of a Batman?'"] --> D["Retrieved Documents<br/>d₁, d₂, ..."]
    end

    D --> EVAL

    subgraph EVAL["🧭 Retrieval Evaluator"]
        E["Ask: Are the retrieved<br/>documents relevant to x?"]
    end

    EVAL --> Correct{{"✅ Correct"}}
    EVAL --> Ambiguous{{"⚠️ Ambiguous"}}
    EVAL --> Incorrect{{"❌ Incorrect"}}

    Correct --> REFINE
    Ambiguous --> REFINE
    Ambiguous --> SEARCH
    Incorrect --> SEARCH

    subgraph REFINE["📄 Knowledge Refinement"]
        direction LR
        R1["Decompose docs<br/>into knowledge strips"] --> R2["Filter<br/>irrelevant strips"] --> R3["Recompose<br/>→ internal knowledge k_in"]
    end

    subgraph SEARCH["🌐 Knowledge Searching"]
        direction LR
        S1["Rewrite query<br/>into search-friendly form"] --> S2["Web search"] --> S3["Select top results<br/>→ external knowledge k_ex"]
    end

    REFINE --> GEN
    SEARCH --> GEN

    subgraph GEN["✨ Generation"]
        direction TB
        G1["Correct: x + k_in"]
        G2["Ambiguous: x + k_in + k_ex"]
        G3["Incorrect: x + k_ex"]
        G1 --> GENERATOR["LLM Generator"]
        G2 --> GENERATOR
        G3 --> GENERATOR
    end

    GENERATOR --> ANSWER["Final Answer"]
```

**Pipeline stages:**
1. **Retrieval** – a query is embedded and used to fetch candidate documents from a FAISS vector store.
2. **Retrieval Evaluator** – an LLM (or lightweight classifier) scores each retrieved document's relevance to the query and buckets the result into `Correct`, `Incorrect`, or `Ambiguous`.
3. **Knowledge Refinement** (`Correct` / `Ambiguous`) – documents are decomposed into fine-grained "knowledge strips," irrelevant strips are filtered out, and the remaining strips are recomposed into internal knowledge (`k_in`).
4. **Knowledge Searching** (`Incorrect` / `Ambiguous`) – the query is rewritten into search-engine-friendly keywords, a web search is issued, and the most relevant results are selected as external knowledge (`k_ex`).
5. **Generation** – the original query plus the corrected knowledge (`k_in`, `k_ex`, or both) is passed to the LLM to produce the final grounded answer.

---

## Repository Structure

```
CRAG-Corrective-RAG-/
├── documents/                     # Source documents used for retrieval
├── basic_rag.ipynb                # Baseline RAG pipeline (retrieval + generation, no correction)
├── retrieval_evaluation.ipynb     # Retrieval Evaluator: scoring document relevance
├── retrieval_refinement.ipynb     # Knowledge Refinement: decompose → filter → recompose strips
├── query_rewrite.ipynb            # Query rewriting for web search
├── web_search_refinement.ipynb    # Knowledge Searching: web search + result selection
├── ambigious.ipynb                # Full pipeline for the Ambiguous case (internal + external knowledge)
├── requirements.txt                # Python dependencies
└── .gitignore
```

Each notebook is meant to be explored roughly in the order above — it builds from a plain RAG baseline up to the complete corrective pipeline.

---

## Tech Stack

- **Orchestration:** [LangGraph](https://github.com/langchain-ai/langgraph), [LangChain](https://github.com/langchain-ai/langchain)
- **LLMs:** Google Gemini (`langchain-google-genai`), Groq (`langchain-groq`)
- **Embeddings:** HuggingFace sentence-transformers (`langchain-huggingface`)
- **Vector store:** [FAISS](https://github.com/facebookresearch/faiss) (`faiss-cpu`)
- **Web search:** used for the external knowledge-searching stage
- **Environment/config:** `python-dotenv`

---

## Setup

### 1. Clone the repo
```bash
git clone https://github.com/PujanPandey07/CRAG-Corrective-RAG-.git
cd CRAG-Corrective-RAG-
```

### 2. Create a virtual environment and install dependencies
```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Configure environment variables
Create a `.env` file in the project root with your API keys:
```env
GOOGLE_API_KEY=your_gemini_api_key
GROQ_API_KEY=your_groq_api_key
```
(Add any web-search provider key here as well, depending on which search tool the `web_search_refinement.ipynb` notebook is configured to use.)

### 4. Run the notebooks
```bash
jupyter notebook
```
Start with `basic_rag.ipynb`, then work through `retrieval_evaluation.ipynb`, `retrieval_refinement.ipynb`, `query_rewrite.ipynb`, `web_search_refinement.ipynb`, and finally `ambigious.ipynb` for the end-to-end corrective pipeline.

---

## Reference

- Yan, S. et al. (2024). *Corrective Retrieval Augmented Generation.* [arXiv:2401.15884](https://arxiv.org/abs/2401.15884)

---

## Author

**Pujan Pandey** — [github.com/PujanPandey07](https://github.com/PujanPandey07)

## License

No license specified yet — consider adding one (e.g. MIT) if you intend others to reuse this code.
