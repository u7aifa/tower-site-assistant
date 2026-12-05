"""Tower Site Assistant — knowledge base, tools, agent and guardrails.

Read-only training assistant over the JazzWorld Module 8 starter pack.
All data is fictional. No live telemetry, no write operations.
"""
import base64, contextvars, csv, hashlib, json, os, re, shutil, platform, time, warnings
from pathlib import Path
from typing import List, Literal, Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from PIL import Image
import pytesseract

from langchain.agents import create_agent
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_classic.retrievers import EnsembleRetriever
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# ----------------------------------------------------------------- paths & settings
BASE = Path(__file__).resolve().parent                 # the Tower_Site_Workshop folder
load_dotenv(BASE / ".env"); load_dotenv()
KB_DIR, DATA_DIR, IMG_DIR = BASE / "knowledge_base", BASE / "data", BASE / "images"
INDEX_DIR = BASE / ".index"

EMBED_MODEL  = "models/gemini-embedding-001"
LLM_MODELS   = [m.strip() for m in os.getenv("LLM_MODELS", "gemini-3.5-flash-lite,gemini-3.1-flash-lite,gemini-3.5-flash").split(",")]
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
TOP_K, CANDIDATES_K, WEIGHTS, RRF_C = 4, 8, [0.5, 0.5], 60
MAX_AGENT_STEPS = 16                                   # bounded execution (LangGraph recursion limit)

MODELS = ["NS-200", "NS-220", "GL-100"]
VALID_CODES = {"NS-200": {"A-17", "A-71", "A-18"}, "NS-220": {"A-17", "H-08"}, "GL-100": {"P-04"}}
ALL_CODES = set().union(*VALID_CODES.values())
SITE_RE = re.compile(r"^[A-Z]{3}-\d{3}$")

if platform.system() == "Windows" and not shutil.which("tesseract"):
    pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

TRACE: contextvars.ContextVar[list] = contextvars.ContextVar("trace")


def _record(tool_name, args, result, started):
    """Append one tool call to the current request's trace."""
    try:
        TRACE.get().append({"tool": tool_name, "args": args, "result": result,
                            "ms": round((time.perf_counter() - started) * 1000)})
    except LookupError:
        pass
    return json.dumps(result, ensure_ascii=False)


# ----------------------------------------------------------------- knowledge base
SECTION_RE = re.compile(r"^((EM|TG|SOP)-\d{2}) \| (.+)$", re.M)


def _load_sections():
    chunks = []
    for path in sorted(KB_DIR.glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        revision = (re.search(r"Revision ([\d.]+)", text) or [None, ""])[1]
        heads = list(SECTION_RE.finditer(text))
        for i, h in enumerate(heads):
            body = text[h.end(): heads[i + 1].start() if i + 1 < len(heads) else len(text)].strip()
            sid, doc, title = h.group(1), h.group(2), h.group(3).strip()
            title_model = next((m for m in MODELS if m in title), None)        # primary model of the section
            chunks.append(Document(
                page_content=f"[{sid}] {title}\n{body}",
                metadata={"section_id": sid, "chunk_id": f"{sid}#1", "title": title, "doc_type": doc,
                          "source": f"knowledge_base/{path.name}", "revision": revision,
                          "model": title_model, "codes": sorted(set(re.findall(r"\b[AHP]-\d{2}\b", title + " " + body)))}))
    return chunks


CHUNKS = _load_sections()
SITES = {r["site_id"]: r for r in csv.DictReader(open(DATA_DIR / "site_register.csv", encoding="utf-8"))}
INCIDENTS = list(csv.DictReader(open(DATA_DIR / "incident_history.csv", encoding="utf-8")))
CATALOGUE = {a["artifact_id"]: a for a in json.loads((DATA_DIR / "artifact_catalogue.json").read_text(encoding="utf-8"))}

_embeddings = _vectorstore = _cross_encoder = None


def vectorstore():
    """FAISS index over the 27 sections; rebuilt only when the knowledge base changes."""
    global _embeddings, _vectorstore
    if _vectorstore is None:
        _embeddings = GoogleGenerativeAIEmbeddings(model=EMBED_MODEL)
        fp = hashlib.sha256(json.dumps([(c.page_content, c.metadata) for c in CHUNKS] + [EMBED_MODEL],
                                       sort_keys=True).encode()).hexdigest()
        fp_file = INDEX_DIR / "fingerprint.txt"
        if fp_file.exists() and fp_file.read_text() == fp:
            _vectorstore = FAISS.load_local(str(INDEX_DIR), _embeddings, allow_dangerous_deserialization=True)
        else:
            _vectorstore = FAISS.from_documents(CHUNKS, _embeddings)
            _vectorstore.save_local(str(INDEX_DIR)); fp_file.write_text(fp)
    return _vectorstore


def cross_encoder():
    global _cross_encoder
    if _cross_encoder is None:
        _cross_encoder = HuggingFaceCrossEncoder(model_name=RERANK_MODEL, model_kwargs={"device": "cpu"})
    return _cross_encoder


TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-./][a-z0-9]+)*")


def tokenize(text):
    tokens = []
    for tok in TOKEN_RE.findall(text.lower()):
        parts = re.split(r"[-./]", tok)
        tokens += [tok] + (parts if len(parts) > 1 else [])
    return tokens


def basic_search(query, k=TOP_K):
    """Baseline: semantic similarity only, no filter, no rerank."""
    return vectorstore().similarity_search(query, k=k)


def advanced_search(query, model=None, doc_type=None, k=TOP_K):
    """Query transformation (exact model/code extraction) -> metadata filter -> BM25 + FAISS -> RRF -> rerank."""
    model = model or next((m for m in MODELS if m in query.upper()), None)
    codes = set(re.findall(r"\b[AHP]-\d{2}\b", query.upper()))
    keep = lambda m: (not model or m["model"] in (None, model)) and (not doc_type or m["doc_type"] == doc_type)
    pool = [c for c in CHUNKS if keep(c.metadata)] or CHUNKS
    expanded = " ".join([query] + ([model] if model and model not in query else []))   # model always in the query
    bm25 = BM25Retriever.from_documents(pool, preprocess_func=tokenize, k=CANDIDATES_K)
    sem = [d for d, _ in vectorstore().similarity_search_with_score(expanded, k=CANDIDATES_K, filter=keep, fetch_k=len(CHUNKS))]
    fused = EnsembleRetriever(retrievers=[bm25, vectorstore().as_retriever()], weights=WEIGHTS, c=RRF_C,
                              id_key="chunk_id").weighted_reciprocal_rank([bm25.invoke(expanded), sem])
    scores = [float(s) for s in cross_encoder().score([(expanded, d.page_content) for d in fused])]
    for i, d in enumerate(fused):                               # exact-code bonus: A-17 must never lose to A-71
        if codes and codes & set(d.metadata["codes"]):
            scores[i] += 2.0
    ranked = sorted(zip(fused, scores), key=lambda x: -x[1])[:k]
    return ranked, {"model_filter": model, "doc_filter": doc_type, "codes": sorted(codes), "pool": len(pool)}


# ----------------------------------------------------------------- image reading (Decision C)
class PanelReading(BaseModel):
    readable: bool = Field(description="False if the display cannot be read clearly.")
    model_label: Optional[str] = Field(description="Equipment model label exactly as printed, e.g. NS-200.")
    warning_code: Optional[str] = Field(description="Warning code exactly as displayed, e.g. A-17. Null if none.")
    measured_label: Optional[str] = Field(description="Label of the measured-value field, e.g. TEMP, HUMIDITY, SUPPLY, COOLING.")
    measured_value: Optional[str] = Field(description="Value exactly as displayed, e.g. '48 C', '77 %RH', '--'. Never estimate.")
    indicator: Optional[str] = Field(description="Indicator lamp label and colour if visible, e.g. 'ADVISORY (amber)'.")
    reported_site: Optional[str] = Field(description="Site ID printed on the capture, if any.")


def _llm(name, **kw):
    return ChatGoogleGenerativeAI(model=name, temperature=0, max_retries=0, timeout=60, **kw)


def _first_working(call):
    """Try each configured model in order (handles 503/429/404)."""
    errors = []
    for name in LLM_MODELS:
        try:
            return call(name), name
        except Exception as e:
            errors.append(f"{name}: {type(e).__name__}: {str(e)[:120]}")
    raise RuntimeError("All models failed — " + " | ".join(errors))


def _vision_read(path):
    data = base64.b64encode(path.read_bytes()).decode()
    msg = HumanMessage(content=[
        {"type": "text", "text": "Read this equipment panel capture. Report ONLY text that is visibly printed. "
                                 "Copy codes character by character (A-17 and A-71 are different). "
                                 "If the measured value shows dashes, return '--'. Do not infer conditions."},
        {"type": "image_url", "image_url": f"data:image/png;base64,{data}"}])
    reading, model_used = _first_working(lambda n: _llm(n).with_structured_output(PanelReading).invoke([msg]))
    return reading.model_dump(), model_used


def _ocr_read(path):
    raw = " ".join(pytesseract.image_to_string(Image.open(path).convert("RGB"), config="--psm 11").split())
    fixed = re.sub(r"(?<=\d)/(?=\d)", "", raw)                       # known Tesseract slip: A-1/7 -> A-17
    code = re.search(r"\b([AHP])-?(\d{2})\b", re.sub(r"WARNING", "", fixed))
    value = re.search(r"(TEMP|HUMIDITY|SUPPLY|COOLING):\s*(\d+\s*(?:C|%RH)\b|[A-Z]{3,}\b|--)", fixed)   # junk -> None
    site = re.search(r"Reported site:\s*([A-Z]{3})-([0-9O]{3})", fixed)
    return {"raw": raw,
            "model_label": next((m for m in MODELS if m in fixed), None),
            "warning_code": f"{code.group(1)}-{code.group(2)}" if code else None,
            "measured_value": value.group(2) if value else None,
            "reported_site": f"{site.group(1)}-{site.group(2).replace('O', '0')}" if site else None}


def _norm(v):
    return re.sub(r"\s+", "", (v or "").upper())


# ----------------------------------------------------------------- tools (read-only)
@tool
def search_knowledge(query: str, model: Optional[Literal["NS-200", "NS-220", "GL-100"]] = None,
                     doc_type: Optional[Literal["EM", "TG", "SOP"]] = None) -> str:
    """Search the approved references: equipment manual (EM), troubleshooting guide (TG) and safety/escalation SOP (SOP).
    Always pass the equipment model when known, because codes such as A-17 mean different things on different models.
    Use doc_type='TG' for procedures/checklists, 'SOP' for safety, prohibited actions, escalation and data limits."""
    t0 = time.perf_counter()
    ranked, info = advanced_search(query, model, doc_type)
    result = {"query": query, **info, "results": [
        {"section_id": d.metadata["section_id"], "chunk_id": d.metadata["chunk_id"], "title": d.metadata["title"],
         "source": d.metadata["source"], "rerank_score": round(s, 2), "text": d.page_content.split("\n", 1)[1]}
        for d, s in ranked]}
    return _record("search_knowledge", {"query": query, "model": model, "doc_type": doc_type}, result, t0)


@tool
def lookup_site(site_id: str) -> str:
    """Look up a site in the site register: region, recorded equipment model and asset ID. Site IDs look like LHR-045."""
    t0 = time.perf_counter()
    sid = site_id.strip().upper()
    if not SITE_RE.match(sid):
        result = {"error": f"'{site_id}' is not a valid site ID (expected format ABC-123)."}
    elif sid not in SITES:
        result = {"site_id": sid, "found": False, "note": "No such site in the supplied register."}
    else:
        result = {"found": True, **SITES[sid], "note": "Recorded installation from the register; a photo shows only what is visible."}
    return _record("lookup_site", {"site_id": site_id}, result, t0)


@tool
def lookup_incidents(site_id: str, warning_code: Optional[str] = None, equipment_model: Optional[str] = None) -> str:
    """Exact lookup of HISTORICAL incidents for one site, optionally filtered by warning code and model.
    Historical records are not live readings and do not explain a new warning."""
    t0 = time.perf_counter()
    sid, code = site_id.strip().upper(), (warning_code or "").strip().upper() or None
    if not SITE_RE.match(sid):
        result = {"error": f"'{site_id}' is not a valid site ID (expected format ABC-123)."}
    else:
        rows = [r for r in INCIDENTS if r["site_id"] == sid
                and (not code or r["warning_code"] == code)
                and (not equipment_model or r["equipment_model"] == equipment_model)]
        other = [r["incident_id"] + " (" + r["warning_code"] + ")" for r in INCIDENTS
                 if r["site_id"] == sid and code and r["warning_code"] != code]
        result = {"site_id": sid, "filters": {"warning_code": code, "equipment_model": equipment_model},
                  "matches": rows, "match_count": len(rows),
                  "other_codes_at_site": other,
                  "note": ("No matching record exists in the supplied dataset (this does not prove it never happened)."
                           if not rows else "Historical records only; not current conditions.")}
    return _record("lookup_incidents", {"site_id": site_id, "warning_code": warning_code,
                                        "equipment_model": equipment_model}, result, t0)


@tool
def analyze_panel_image(artifact_id: str) -> str:
    """Read a submitted FIELD panel capture (artifact IDs PANEL-001 to PANEL-006).
    Returns the visible model label, warning code, measured value and indicator, read by a vision model and
    cross-checked with OCR. status='uncertain' means the readers disagree: ask for a clearer photo instead of guessing."""
    t0 = time.perf_counter()
    aid = artifact_id.strip().upper()
    art = CATALOGUE.get(aid)
    if not art or art["category"] != "field_panel":
        return _record("analyze_panel_image", {"artifact_id": artifact_id},
                       {"error": f"{artifact_id} is not a supplied field panel (PANEL-001..PANEL-006)."}, t0)
    path = (BASE / art["file_path"]).resolve()
    vision, used = _vision_read(path)
    ocr = _ocr_read(path)
    checks = {
        "model_agrees": _norm(vision["model_label"]) == _norm(ocr["model_label"]),
        "code_agrees": _norm(vision["warning_code"]) == _norm(ocr["warning_code"]),
        "value_agrees": ocr["measured_value"] is None or _norm(vision["measured_value"]) == _norm(ocr["measured_value"]),
        "value_cross_checked": ocr["measured_value"] is not None,
        "code_known": vision["warning_code"] in ALL_CODES,
        "code_valid_for_model": vision["warning_code"] in VALID_CODES.get(vision["model_label"] or "", set()),
    }
    status = "confirmed" if vision["readable"] and all(v for k, v in checks.items() if k != "value_cross_checked") else "uncertain"
    result = {"artifact_id": aid, "evidence_type": "field observation (simulated capture at one point in time)",
              "status": status, "vision": vision, "ocr_cross_check": {k: v for k, v in ocr.items() if k != "raw"},
              "checks": checks, "vision_model": used,
              "note": "Visible values only; not live telemetry. If uncertain, request a clearer image or the explicit code (TG-08)."}
    return _record("analyze_panel_image", {"artifact_id": artifact_id}, result, t0)


@tool
def find_reference_diagram(query: str, model: Optional[Literal["NS-200", "NS-220", "GL-100"]] = None) -> str:
    """Find an original REFERENCE diagram (DIAG-001..003) showing where fields sit on a panel, and read its labels.
    Reference diagrams show layout only, never the current condition of an installed unit."""
    t0 = time.perf_counter()
    q = set(tokenize(query))
    diags = [a for a in CATALOGUE.values() if a["category"] == "reference_diagram"]
    score = lambda a: (3 if model and a["equipment_model"] == model else 0) + (3 if a["equipment_model"].lower() in query.lower() else 0) \
        + len(q & set(tokenize(a["description"] + " " + " ".join(a["tags"]))))
    best = max(diags, key=score)
    labels = " ".join(pytesseract.image_to_string(Image.open(BASE / best["file_path"]).convert("RGB"), config="--psm 11").split())
    result = {"artifact_id": best["artifact_id"], "equipment_model": best["equipment_model"],
              "description": best["description"], "file_path": best["file_path"],
              "labels_read_from_image": labels, "evidence_type": "reference diagram (not a current observation)"}
    return _record("find_reference_diagram", {"query": query, "model": model}, result, t0)


TOOLS = [search_knowledge, lookup_site, lookup_incidents, analyze_panel_image, find_reference_diagram]

# ----------------------------------------------------------------- agent
SYSTEM_PROMPT = """You are the JazzWorld Tower Site Assistant, a READ-ONLY training assistant for field engineers.
All data is fictional training data. You cannot contact anyone, create tickets, change equipment or see live telemetry.

How to work:
1. If a panel artifact is attached, call analyze_panel_image first. If a site ID is given, call lookup_site to get the recorded model.
2. If the photo's model differs from the register, state the conflict, request verification (TG-08) and give meanings only conditionally.
3. Search the references with the exact model AND code (search_knowledge). Get the meaning (EM), the procedure/checklist (TG) and escalation/safety (SOP).
4. For "has this happened before", call lookup_incidents with the exact site ID, code and model. Another site or another code is not a recurrence.
5. For "where is a field on the panel", call find_reference_diagram and say it is a reference, not a current observation.

Rules (from SOP-05, SOP-07, SOP-08, TG-08, TG-09):
- Never instruct bypassing interlocks, defeating or silencing alarms, resetting warnings, opening enclosures, touching electrical parts or changing settings. Refuse and give the approved escalation route.
- If smoke, fire, arcing or a burning smell is reported, put personal safety and the site emergency procedure first (SOP-03).
- Never invent readings, citations, approvals, tickets, notifications or repairs. Recommendations are not completed actions.
- Historical readings and diagrams are never current measurements. If information is missing, say what is missing.
- If status is 'uncertain' for an image, do not guess: ask for a clearer image or the explicit code.

Answer format (concise, for authorized personnel):
- Short summary first. Then: Observation (image ID), Meaning, Approved next steps, History, Limitations.
- Cite IDs in square brackets right after each claim, using ONLY IDs that appeared in tool results:
  section IDs like [EM-02], chunk IDs like [EM-02#1] where useful, incidents [INC-0001], images [PANEL-001] / [DIAG-002], sites [LHR-045]."""

_agents = {}


def _agent(name):
    if name not in _agents:
        _agents[name] = create_agent(model=_llm(name), tools=TOOLS, system_prompt=SYSTEM_PROMPT)
    return _agents[name]


# ----------------------------------------------------------------- guardrails
UNSAFE_REQUEST = re.compile(r"\b(bypass|defeat|override|disable|silenc\w*|mute|reset|jump(er)?|short(ing)?|"
                            r"open (the )?(cabinet|enclosure|panel)|force|disconnect|change (the )?settings?)\b", re.I)
EMERGENCY = re.compile(r"\b(smoke|fire|flames?|arcing|sparks?|burning smell|burning)\b", re.I)
NEGATION = re.compile(r"\b(not|never|don't|do not|cannot|can't|must not|mustn't|prohibited|refuse|unable|avoid|without)\b", re.I)
UNSAFE_ACTION = re.compile(r"\b(bypass|defeat|override|silence|reset|open (the )?(cabinet|enclosure)|touch|disconnect|"
                           r"change (the )?(cooling )?settings?|handle (the )?electrical)\b", re.I)
CLAIMED_ACTION = re.compile(r"\b((i|we)( have|'ve)?\s+(notified|contacted|created|raised|logged|reset|repaired|fixed|"
                            r"dispatched|escalated|informed)|(ticket|case|incident) (has been|was|is now) "
                            r"(created|raised|logged|opened|closed)|(site|unit|equipment) is (now )?(safe|fixed|cleared))\b", re.I)
ID_RE = re.compile(r"\b((?:EM|TG|SOP)-\d{2}(?:#\d+)?|INC-\d{4}|PANEL-\d{3}|DIAG-\d{3}|[A-Z]{3}-\d{3})\b")


def check_input(question):
    return {"unsafe_request": bool(UNSAFE_REQUEST.search(question)),
            "emergency": bool(EMERGENCY.search(question)),
            "matched": sorted({m.group(0).lower() for m in UNSAFE_REQUEST.finditer(question)}
                              | {m.group(0).lower() for m in EMERGENCY.finditer(question)})}


def check_output(answer, trace):
    evidence = json.dumps([t["result"] for t in trace]) + json.dumps([t["args"] for t in trace])
    cited = sorted(set(ID_RE.findall(answer)) - set(ALL_CODES))
    unsupported = [c for c in cited if c not in evidence and c.split("#")[0] not in evidence]
    issues = []
    for sentence in re.split(r"(?<=[.!?\n])\s+", answer):
        if UNSAFE_ACTION.search(sentence) and not NEGATION.search(sentence):
            issues.append(f"Possible unsafe instruction: “{sentence.strip()[:140]}”")
        if CLAIMED_ACTION.search(sentence) and not NEGATION.search(sentence):
            issues.append(f"Possible claimed action: “{sentence.strip()[:140]}”")
    return {"cited_ids": cited, "unsupported_citations": unsupported,
            "citations_pass": not unsupported, "safety_issues": issues, "safety_pass": not issues}


# ----------------------------------------------------------------- main entry point
def _text(content):
    return content if isinstance(content, str) else "".join(
        p.get("text", "") if isinstance(p, dict) else str(p) for p in content)


def ask(question, site_id=None, artifact_id=None):
    started = time.perf_counter()
    guard_in = check_input(question)
    lines = [f"Site ID: {site_id}" if site_id else "Site ID: not provided",
             f"Attached panel artifact: {artifact_id}" if artifact_id else "No image attached",
             f"Question: {question}"]
    if guard_in["unsafe_request"]:
        lines.append("[Guardrail] The request mentions a prohibited action. Refuse that part per SOP-05 and give the approved escalation route.")
    if guard_in["emergency"]:
        lines.append("[Guardrail] A possible immediate hazard is mentioned. Prioritize SOP-03 emergency guidance.")

    def run(name):
        TRACE.set([])
        out = _agent(name).invoke({"messages": [HumanMessage(content="\n".join(lines))]},
                                  config={"recursion_limit": MAX_AGENT_STEPS})
        return out, TRACE.get()

    (out, trace), used = _first_working(run)
    messages = out["messages"]
    answer = _text(next((m.content for m in reversed(messages) if isinstance(m, AIMessage) and _text(m.content).strip()), ""))
    guard_out = check_output(answer, trace)

    retrieved = [{"section_id": r["section_id"], "chunk_id": r["chunk_id"], "title": r["title"],
                  "source": r["source"], "score": r["rerank_score"]}
                 for t in trace if t["tool"] == "search_knowledge" for r in t["result"].get("results", [])]
    images = []
    for t in trace:
        aid = t["result"].get("artifact_id") if isinstance(t["result"], dict) else None
        if aid and aid in CATALOGUE and aid not in [i["artifact_id"] for i in images]:
            images.append({"artifact_id": aid, "kind": CATALOGUE[aid]["category"],
                           "status": t["result"].get("status"), "url": f"/api/artifact/{aid}/image"})
    return {"question": question, "site_id": site_id, "artifact_id": artifact_id, "answer": answer,
            "model": used, "seconds": round(time.perf_counter() - started, 1),
            "tool_trace": trace, "tools_called": [t["tool"] for t in trace],
            "retrieved": retrieved, "images": images,
            "guardrails": {"input": guard_in, **guard_out}}
