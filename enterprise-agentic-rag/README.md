# Enterprise Agentic RAG

Hybrid search (BM25 + vector), GraphRAG, self-corrective retrieval, reranking,
citation verification and role-based access control, in Python.

## Architecture

```
question -> decompose -> [BM25 | vector | entity graph] --RRF--> rerank -> grade evidence
                              ^  (only chunks the user may read)             |
                              +------------- rewrite query <---- weak -------+
                                                                             |
                                   abstain <--fail-- verify citations <-- generate
```

| Feature | File |
|---|---|
| Loading (txt, md, pdf, docx), chunking | `loaders.py`, `chunking.py` |
| BM25, embeddings, fusion | `bm25.py`, `embeddings.py`, `retrieval.py` |
| GraphRAG (multi-hop, communities) | `graph.py` |
| Reranking | `rerank.py` |
| Self-correcting agent | `agent.py` |
| Citation verification | `verify.py` |
| RBAC, passwords, tokens | `security.py` |
| Storage and audit log | `store.py` |
| REST API, CLI, web UI | `api.py`, `cli.py`, `ui/streamlit_app.py` |
| Evaluation and ablation | `evaluation.py`, `data/eval.json` |

## Quick start (no API key needed)

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m enterprise_rag.cli demo                    # asks for a demo password (8+ characters)
python -m enterprise_rag.cli ask --user bob "Who leads Project Atlas?"
python -m enterprise_rag.cli chat --user alice
pytest
python -m enterprise_rag.evaluation
```

## API and web UI

```bash
export RAG_SECRET_KEY=$(python -c "import secrets; print(secrets.token_hex(32))")
uvicorn enterprise_rag.api:create_app --factory       # docs at http://localhost:8000/docs
pip install -r requirements-ui.txt && streamlit run ui/streamlit_app.py
```

Windows PowerShell: `$env:RAG_SECRET_KEY = python -c "import secrets; print(secrets.token_hex(32))"`

Endpoints: `POST /login`, `POST /ask`, `GET|POST /documents`, `DELETE /documents/{id}`,
`POST /users`, `GET /audit`. Upload, delete, users and audit require the `admin` role.

## Real models

The defaults are offline baselines: extractive answers, hashed n-gram vectors (no
semantic understanding) and a lexical reranker. For real quality:

```bash
pip install -r requirements-ml.txt
export RAG_EMBEDDING_PROVIDER=sentence-transformers RAG_RERANKER=cross-encoder
export RAG_LLM_PROVIDER=anthropic RAG_LLM_API_KEY=...   # or openai, or ollama (local, no key)
export RAG_DB_PATH=rag_semantic.db                      # new index for new embeddings
python -m enterprise_rag.cli demo
```

With a remote provider, the text of retrieved chunks is sent to that provider.

## Access control

A non-admin reads a chunk only with a matching role (or `*`) **and** clearance at or
above its classification (public < internal < confidential < restricted). Filtering
happens before BM25 statistics, vector scoring and graph construction, so restricted
documents cannot influence another user's results.

## Citation verification

Each sentence must cite a retrieved source, share enough keywords with it, and contain
no figure absent from it. With a remote LLM, a second LLM call also judges entailment.
Failing sentences trigger one regeneration and are then removed. This lowers the risk
of hallucination; it does not eliminate it. (The overview listing of graph themes is
marked `grounded: false` offline, because it is not verified prose.)

## Limitations before production

- Indexes are rebuilt in memory per permission set: fine for thousands of chunks, not
  millions (use OpenSearch plus pgvector/Qdrant with metadata filters).
- Entity extraction is a capitalised-phrase heuristic (English only); use an NER or LLM
  extractor for better graphs.
- No login rate limiting, TLS, SSO or database encryption: add these at deployment.
- Offline mode misses paraphrases ("password length" vs "14 characters long") and can
  quote a related but non-answering sentence.
- Re-ingesting a file with the same name replaces the earlier document.
