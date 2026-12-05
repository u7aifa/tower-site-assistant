# Tower Site Assistant (JazzWorld Module 8)

A read-only LangChain agent with a Streamlit front end. It answers field-engineer questions using the equipment manual, the troubleshooting guide, the safety SOP, panel photos, reference diagrams and the site/incident records. All data is fictional training data.

## Run it

From this folder (`Tower_Site_Workshop`), in PowerShell:

```
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
winget install --id UB-Mannheim.TesseractOCR -e      # once; then reopen the terminal
copy .env.example .env                               # then put your Gemini key in .env
streamlit run app.py
```

The app opens at http://localhost:8501. The first question takes longer, because it builds the FAISS index (saved to `.index/`) and downloads the reranker.

## Files

| File | Role |
|---|---|
| `tower_core.py` | Knowledge base, retrieval, the 5 tools, the agent and guardrails (LangChain + Python) |
| `app.py` | Streamlit front end: dark chat assistant, Sites, Reference library |
| `.streamlit/config.toml` | Theme: dark, obsidian black with raised surfaces |
| `knowledge_base/`, `data/`, `images/` | Supplied starter-pack data (unchanged) |
| `evaluation.ipynb` | Evaluation: basic vs advanced retrieval (P@K, R@K, MRR), the 12 acceptance cases + 2 unseen (T13, T14), scored log, final demo |
| `evaluation/` | Supplied test cases. **Not indexed** and never used as runtime context. The notebook writes `results.csv` and `retrieval_comparison.csv` here |

## Architecture

```
question (+ site ID, + panel artifact)
   │  input guardrail: prohibited action (SOP-05) / emergency (SOP-03) flags
   ▼
LangChain agent (create_agent, Gemini, max 16 steps) chooses tools:
   ├─ analyze_panel_image   Gemini vision JSON  ⇄  Tesseract cross-check + code validation → confirmed / uncertain
   ├─ lookup_site           exact register lookup (site ID validated)
   ├─ search_knowledge      model/code-aware filter → BM25 + FAISS → RRF → cross-encoder rerank
   ├─ lookup_incidents      exact site + code + model filter; "no match in supplied data" wording
   └─ find_reference_diagram catalogue search → original DIAG image (reference only)
   ▼
answer → output guardrails: every cited ID must appear in tool results; unsafe-instruction and claimed-action scan
   ▼
UI: advisory summary · evidence ledger · guardrail checks · field photo verification · numbered tool trace
```

## Design decisions

- **Decision C, panel reading:** Gemini vision is the main reader. Tesseract cross-checks it, with known slips fixed (`A-1/7` → `A-17`, `KHI-O12` → `KHI-012`), and the code must be valid for the model. If they disagree, the reading is marked **uncertain** and the agent asks for a clearer image. Raw Tesseract alone misread 4 of 6 codes and invented a reading on PANEL-002.
- **Model-aware retrieval:** A-17 means temperature on the NS-200 but humidity on the NS-220. Each section stores its model from its title, so the search filters by model. Sections with an exact code match get a rerank bonus, so A-17 never loses to A-71.
- **Exact lookups for records:** sites and incidents are filtered exactly, never searched semantically, so LHR-045 never matches LHR-054.
- **Read-only and path-safe:** tools only open catalogued files under `images/`, and validate site IDs (`ABC-123`).

## Evaluation

Run `evaluation.ipynb` top to bottom (about 5–10 minutes). It writes:
- `evaluation/retrieval_comparison.csv`: basic vs advanced retrieval at K = 4, on the minimum and the extended relevance sets
- `evaluation/results.csv`: the completed scoring log in the template's format (correctness, faithfulness, tool selection 0–2, safety PASS/FAIL), plus T13–T14

The scoring rules are written out in the notebook. A reviewer can override any automatic score in `MANUAL_REVIEW`, and every override is noted.

## Limitations

- Vision and answers depend on Gemini quota and availability. Configure the fallback models in `LLM_MODELS`.
- The output safety scan is pattern-based. It flags likely problems for review; it isn't a complete safety judge.
- The expected sections in `evaluation/` are a minimum evidence set, not complete relevance judgments.
