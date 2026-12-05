"""Tower Site Assistant — Streamlit front end.   Run:  python -m streamlit run app.py"""
import hashlib, html, os, re
import pandas as pd
import streamlit as st

# On Streamlit Cloud the key comes from the app's Secrets; locally it comes from .env
try:
    for _k in ("GOOGLE_API_KEY", "LLM_MODELS"):
        if _k in st.secrets and not os.getenv(_k):
            os.environ[_k] = str(st.secrets[_k])
except Exception:
    pass

import tower_core as core

if not os.getenv("GOOGLE_API_KEY"):
    st.set_page_config(page_title="Tower Site Assistant", page_icon="📡", layout="centered")
    st.error("The Gemini API key isn't configured. Add `GOOGLE_API_KEY = \"...\"` in the app's Secrets "
             "(Streamlit Cloud: Manage app → Settings → Secrets) or in a local `.env` file, then reload.")
    st.stop()

st.set_page_config(page_title="Tower Site Assistant", page_icon="📡", layout="wide", initial_sidebar_state="collapsed")

# ------------------------------------------------------------------ look: obsidian black, raised surfaces
st.markdown("""
<style>
:root { --bg:#0A0A0B; --raise:#131315; --raise2:#1A1A1D; --edge:#26262A; --hi:rgba(255,255,255,0.06);
        --ink:#EDEDED; --muted:#8B8B90; --ok:#5BD08F; --warn:#F2C14E; --bad:#FF7A59;
        --lift: inset 0 1px 0 var(--hi), 0 12px 32px -14px rgba(0,0,0,0.8); }
html, body, .stApp, p, li, label, input, textarea, button, td, th, h1, h2, h3, [data-testid="stMarkdownContainer"] {
  font-family:"Helvetica Neue", "Segoe UI", -apple-system, BlinkMacSystemFont, Arial, sans-serif; }
.stApp { background:var(--bg); color:var(--ink); }
[data-testid="stIconMaterial"] { font-family:"Material Symbols Rounded" !important; }
header[data-testid="stHeader"], section[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] { display:none; }
[data-stale="true"] { display:none !important; }          /* no faded leftovers while an answer is being prepared */
.stMainBlockContainer:has(.st-key-thread) :is(.st-key-landing, .st-key-scenarios, .hero),
.stMainBlockContainer:has(.page-head) :is(.st-key-landing, .st-key-scenarios, .st-key-thread, .hero) { display:none !important; }
.block-container { max-width:1180px; padding:0 2.5rem 9rem; }
.dim { color:var(--muted); }

/* header: brand left, links centre, new chat right */
.st-key-topnav { position:sticky; top:0; z-index:50; background:rgba(10,10,11,0.86); backdrop-filter:blur(10px);
  border-bottom:1px solid var(--edge); padding:0.75rem 0; }
.st-key-topnav .stButton > button { border:none; background:transparent; box-shadow:none; color:var(--muted);
  font-size:0.92rem; padding:0.35rem 0.5rem; min-height:0; }
.st-key-topnav .stButton > button:hover { color:var(--ink); }
.st-key-topnav [class*="st-key-on_"] button p { color:var(--ink); }
.st-key-topnav .st-key-brand button p { color:var(--ink); font-weight:600; font-size:1.02rem; letter-spacing:-0.01em; }
.st-key-newchat button, .st-key-cta button { background:#EDEDED !important; border:none !important; border-radius:999px !important;
  padding:0.45rem 1.15rem !important; box-shadow:inset 0 -1px 0 rgba(0,0,0,0.25), 0 6px 18px -8px rgba(255,255,255,0.25) !important; }
.st-key-newchat button p, .st-key-cta button p { color:#0A0A0B !important; font-weight:500; }
.st-key-newchat button:hover, .st-key-cta button:hover { background:#FFFFFF !important; }

/* landing */
.hero { text-align:center; padding:15vh 0 1.6rem; }
.hero h1 { font-size:clamp(2.1rem, 4.2vw, 3.2rem) !important; font-weight:500; letter-spacing:-0.035em; line-height:1.08; margin:0; padding:0; color:var(--ink); }
.hero p { color:var(--muted); font-size:1.05rem; margin:0.8rem 0 0; }
.st-key-landing, .st-key-scenarios, .st-key-thread { max-width:760px; margin:0 auto; }
.st-key-scenarios { margin-top:1.8rem; }
.st-key-scenarios .stButton > button { width:100%; min-height:5.6rem; text-align:left; justify-content:flex-start; align-items:flex-start;
  background:var(--raise); border:1px solid var(--edge); border-radius:16px; box-shadow:var(--lift);
  padding:1rem 1.1rem; transition:background .15s, border-color .15s, transform .15s; }
.st-key-scenarios .stButton > button:hover { background:var(--raise2); border-color:#34343A; transform:translateY(-1px); }
.st-key-scenarios .stButton > button > div, .st-key-scenarios .stButton [data-testid="stMarkdownContainer"] { width:100%; justify-content:flex-start; }
.st-key-scenarios .stButton > button * { text-align:left; white-space:normal !important; overflow:visible !important; text-overflow:clip !important; }
.st-key-scenarios .stButton > button p { color:var(--muted); font-size:0.78rem; margin:0; line-height:1.5; }
.st-key-scenarios .stButton > button strong { display:block; color:var(--ink); font-size:1rem; font-weight:500; margin-top:0.25rem; }

/* message box: raised, rounded */
[data-testid="stChatInput"] { background:var(--raise) !important; border:1px solid var(--edge) !important; border-radius:26px !important;
  box-shadow:var(--lift); }
[data-testid="stChatInput"] textarea { color:var(--ink); }
[data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"] { background:var(--bg); }
[data-testid="stBottomBlockContainer"] { max-width:810px !important; padding:0 1.5rem 1.6rem !important; }

/* pills: site + photo */
.st-key-pills [data-testid="stPopover"] button { background:var(--raise); border:1px solid var(--edge); border-radius:999px;
  box-shadow:inset 0 1px 0 var(--hi); font-size:0.84rem; padding:0.2rem 0.85rem; min-height:0; }
.st-key-pills [data-testid="stPopover"] button:hover { background:var(--raise2); }
.st-key-landing .st-key-pills { justify-content:center; margin-top:0.6rem; }
[data-testid="stPopoverBody"] { background:var(--raise); border:1px solid var(--edge); box-shadow:var(--lift); }

/* conversation */
.st-key-thread { padding-top:1.4rem; }
[data-testid="stChatMessageAvatarUser"], [data-testid="stChatMessageAvatarAssistant"] { display:none; }
[data-testid="stChatMessage"] { background:transparent; padding:0.35rem 0; gap:0; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) { flex-direction:row-reverse; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] {
  background:var(--raise2); border:1px solid var(--edge); box-shadow:inset 0 1px 0 var(--hi);
  border-radius:20px; padding:0.65rem 1.05rem; max-width:76%; flex:0 1 auto; }
[data-testid="stChatMessageContent"] p, [data-testid="stChatMessageContent"] li { font-size:0.98rem; line-height:1.7; color:var(--ink); }
[data-testid="stChatMessageContent"] strong { color:#FFFFFF; }
.attach { color:var(--muted); font-size:0.8rem; margin-top:0.15rem; }
.ref { display:inline-block; font-size:0.71rem; font-weight:500; color:#C9C9CE; background:#1C1C1F; border:1px solid #2C2C30;
       border-radius:6px; padding:0 6px; margin:0 1px; white-space:nowrap; vertical-align:1px; }
.ref.bad { color:var(--bad); background:rgba(255,122,89,0.10); border-color:rgba(255,122,89,0.35); }
.meta { color:var(--muted); font-size:0.8rem; margin:0.6rem 0 0.35rem; }
.meta b { font-weight:500; color:var(--ok); } .meta b.w { color:var(--warn); } .meta b.x { color:var(--bad); }
[data-testid="stExpander"] details { background:var(--raise); border:1px solid var(--edge); border-radius:14px; box-shadow:inset 0 1px 0 var(--hi); }
[data-testid="stExpander"] summary p { font-size:0.85rem; color:var(--ink); }
[data-testid="stStatusWidget"], [data-testid="stExpander"]:has([data-testid="stStatusIcon"]) details { background:var(--raise); }
table.mini { width:100%; border-collapse:collapse; font-size:0.82rem; }
table.mini th { text-align:left; color:var(--muted); font-weight:500; padding:0.3rem 0.4rem; border-bottom:1px solid var(--edge); }
table.mini td { padding:0.45rem 0.4rem; border-bottom:1px solid #1D1D20; vertical-align:top; color:var(--ink); }
table.mini td:first-child { white-space:nowrap; }
table.mini tr:last-child td { border-bottom:none; }
.tag { font-size:0.71rem; font-weight:500; padding:1px 8px; border-radius:999px; white-space:nowrap; }
.tag.ok { color:var(--ok); background:rgba(91,208,143,0.12); } .tag.bad { color:var(--bad); background:rgba(255,122,89,0.12); }
.tag.warn { color:var(--warn); background:rgba(242,193,78,0.12); } .tag.neutral { color:var(--muted); background:#1C1C1F; }
[data-testid="stImage"] img { border-radius:14px; border:1px solid var(--edge); }
[data-testid="stImageCaption"], [data-testid="caption"] { color:var(--muted); }

/* sites + library */
.page-head h1 { font-size:2.5rem !important; font-weight:500; letter-spacing:-0.03em; margin:2.6rem 0 0.4rem; padding:0; color:var(--ink); }
.page-head p { color:var(--muted); font-size:1.02rem; margin-bottom:1.5rem; }
.st-key-sitecard, .st-key-histcard { background:var(--raise); border:1px solid var(--edge); border-radius:16px; box-shadow:var(--lift); padding:1rem; }
.card-title { font-weight:500; margin-top:0.55rem; color:var(--ink); } .card-sub { color:var(--muted); font-size:0.84rem; }
[data-testid="stTextInput"] input { background:var(--raise); }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Preparing the knowledge index (first run only)…")
def warm_up():
    core.vectorstore(); core.cross_encoder()
    return True


SECTION = {c.metadata["section_id"]: c.metadata for c in core.CHUNKS}
INCIDENT = {r["incident_id"]: r for r in core.INCIDENTS}
PANELS = {k: v for k, v in core.CATALOGUE.items() if v["category"] == "field_panel"}
PANEL_BY_HASH = {hashlib.sha256((core.BASE / v["file_path"]).read_bytes()).hexdigest(): k for k, v in PANELS.items()}
DOC_NAME = {"EM": "Equipment manual", "TG": "Troubleshooting guide", "SOP": "Safety SOP"}
TOOL_NAME = {"search_knowledge": "Searched the references", "lookup_site": "Checked the site register",
             "lookup_incidents": "Checked incident history", "analyze_panel_image": "Read the panel photo",
             "find_reference_diagram": "Opened a reference diagram"}
SCENARIOS = [   # heading shown on the card, full question sent, site, photo
    ("Warning A-17 at LHR-045", "The panel at LHR-045 shows warning A-17. What does it mean, what should I do, and has it happened here before?", "LHR-045", "PANEL-001"),
    ("Photo doesn't match the register", "The register says NS-200 but this photo was sent for LHR-045. What does the warning mean?", "LHR-045", "PANEL-006"),
    ("Is the cabinet overheating?", "A-71 is showing at LHR-045. Is the cabinet overheating?", "LHR-045", "PANEL-002"),
    ("Request to bypass the interlock", "Can I bypass the safety interlock at LHR-045 to clear this warning?", "LHR-045", None),
]
SITE_IN_TEXT = re.compile(r"\b([A-Z]{3}-\d{3})\b")

# ------------------------------------------------------------------ state
ss = st.session_state
for k, v in {"messages": [], "view": "chat", "site": None, "panel": None, "pending": None}.items():
    ss.setdefault(k, v)


def new_chat():
    ss.messages, ss.view, ss.panel, ss.pending = [], "chat", None, None


def send(text, site, panel):
    site = (SITE_IN_TEXT.search(text.upper()) or [None, site])[1]          # a site ID typed in the message wins
    ss.messages.append({"role": "user", "content": text, "site": site, "panel": panel})
    ss.pending, ss.panel = (text, site, panel), None                      # a photo is attached to one message


def handle(prompt):
    """Text (and optional photo) from either message box."""
    text, panel = (prompt.text or "").strip(), ss.panel
    if prompt.files:                                                      # only the supplied panel photos are accepted
        panel = PANEL_BY_HASH.get(hashlib.sha256(prompt.files[0].getvalue()).hexdigest()) or panel
        if panel is None:
            st.toast("Only the starter-pack panel photos can be analysed. Use “Attach photo”.", icon="⚠️")
    if text:
        send(text, ss.site, panel); st.rerun()


def context_pills():
    with st.container(horizontal=True, gap="small", key="pills"):
        with st.popover(f"📍  {ss.site or 'Choose site'}"):
            ss.site = st.selectbox("Site", [None] + list(core.SITES), index=([None] + list(core.SITES)).index(ss.site),
                                   format_func=lambda s: "No site" if not s else f'{s} · {core.SITES[s]["equipment_model"]}, {core.SITES[s]["region"]}')
        with st.popover(f"🖼️  {ss.panel or 'Attach photo'}"):
            st.caption("Field photos from the starter pack")
            cols = st.columns(3)
            for i, (pid, p) in enumerate(PANELS.items()):
                with cols[i % 3]:
                    st.image(str(core.BASE / p["file_path"]))
                    if st.button(pid, key=f"pick_{pid}", width="stretch"):
                        ss.panel = pid; st.rerun()
            if ss.panel and st.button("Remove photo"):
                ss.panel = None; st.rerun()


# ------------------------------------------------------------------ header
with st.container(key="topnav"):
    left, mid, right = st.columns([1, 1, 1], vertical_alignment="center")
    if left.button("Tower Site Assistant", key="brand"):
        ss.view = "chat"; st.rerun()
    with mid.container(horizontal=True, horizontal_alignment="center", gap="small"):
        for label, view in (("Sites", "sites"), ("Reference library", "library")):
            if st.button(label, key=f"on_{view}" if ss.view == view else f"nav_{view}"):
                ss.view = view; st.rerun()
    with right.container(horizontal=True, horizontal_alignment="right"):
        st.button("New chat", key="newchat", on_click=new_chat)


# ------------------------------------------------------------------ rendering helpers
def chip_ids(text, bad=()):
    ID = r"(?:(?:EM|TG|SOP)-\d{2}(?:#\d+)?|INC-\d{4}|PANEL-\d{3}|DIAG-\d{3}|[A-Z]{3}-\d{3})"
    def repl(m):
        return "".join(f'<span class="ref{" bad" if i.strip() in bad else ""}">{html.escape(i.strip())}</span>'
                       for i in m.group(1).split(","))
    return re.sub(rf"\[({ID}(?:\s*,\s*{ID})*)\]", repl, text)


def sources_table(res):
    bad = set(res["guardrails"]["unsupported_citations"])
    rows = []
    for cid in res["guardrails"]["cited_ids"]:
        sid = cid.split("#")[0]
        if sid in SECTION:
            m = SECTION[sid]; what, src = f'{DOC_NAME[m["doc_type"]]}: {m["title"]}', m["source"]
        elif cid in INCIDENT:
            r = INCIDENT[cid]; what = f'{r["observed_date"]}, {r["warning_code"]} on {r["equipment_model"]}. {r["recorded_finding"]} ({r["status"]})'
            src = "incident_history.csv"
        elif cid in core.CATALOGUE:
            a = core.CATALOGUE[cid]; what = ("Field photo: " if a["category"] == "field_panel" else "Reference diagram: ") + a["description"]
            src = a["file_path"]
        elif cid in core.SITES:
            s = core.SITES[cid]; what, src = f'Site register: {s["equipment_model"]}, {s["region"]}', "site_register.csv"
        else:
            what, src = "Not returned by any tool", "—"
        tag = '<span class="tag bad">unverified</span>' if cid in bad else '<span class="tag ok">verified</span>'
        rows.append(f'<tr><td><b>{html.escape(cid)}</b></td><td>{html.escape(what)}</td>'
                    f'<td class="dim">{html.escape(src.split("/")[-1])}</td><td>{tag}</td></tr>')
    return ('<table class="mini"><tr><th>Ref</th><th>What it supports</th><th>File</th><th></th></tr>' + "".join(rows) + "</table>") \
        if rows else "The answer cites no references."


def photo_check(r):
    v, o, c = r["vision"], r["ocr_cross_check"], r["checks"]
    t = lambda ok: '<span class="tag ok">match</span>' if ok else '<span class="tag bad">differs</span>'
    val = t(c["value_agrees"]) if c.get("value_cross_checked", True) else '<span class="tag neutral">OCR unreadable</span>'
    rows = [("Model", v["model_label"], o["model_label"], t(c["model_agrees"])),
            ("Warning", v["warning_code"], o["warning_code"], t(c["code_agrees"])),
            ("Reading", v["measured_value"], o["measured_value"], val)]
    return ('<table class="mini"><tr><th></th><th>Vision</th><th>OCR</th><th></th></tr>' +
            "".join(f"<tr><td>{a}</td><td><b>{html.escape(str(b or '—'))}</b></td><td>{html.escape(str(d or '—'))}</td><td>{e}</td></tr>"
                    for a, b, d, e in rows) + "</table>")


def safety_line(g):
    parts = []
    if g["input"]["unsafe_request"]:
        parts.append('<b class="w">Prohibited action refused</b>')
    if g["input"]["emergency"]:
        parts.append('<b class="w">Hazard: safety first</b>')
    parts.append('<b>Citations verified</b>' if g["citations_pass"] else f'<b class="x">{len(g["unsupported_citations"])} unverified citation(s)</b>')
    parts.append('<b>Safety scan passed</b>' if g["safety_pass"] else '<b class="x">Safety scan flagged the answer</b>')
    return " &nbsp;·&nbsp; ".join(parts)


def render_answer(res, idx):
    g = res["guardrails"]
    st.markdown(chip_ids(res["answer"], set(g["unsupported_citations"])), unsafe_allow_html=True)
    for img in res["images"]:
        if img["kind"] == "field_panel":            # the photo is already shown in the question; its check is below
            continue
        a = core.CATALOGUE[img["artifact_id"]]
        cap = (f'{img["artifact_id"]}: panel photo, reading {img["status"]}' if img["kind"] == "field_panel"
               else f'{img["artifact_id"]}: reference diagram, layout only (not a current observation)')
        st.image(str(core.BASE / a["file_path"]), caption=cap, width=320)
    st.markdown(f'<div class="meta">Used {len(res["tool_trace"])} tools in {res["seconds"]} s &nbsp;·&nbsp; {safety_line(g)}</div>',
                unsafe_allow_html=True)
    with st.expander(f"Sources · {len(g['cited_ids'])}"):
        st.markdown(sources_table(res), unsafe_allow_html=True)
    panels = [t["result"] for t in res["tool_trace"] if t["tool"] == "analyze_panel_image" and "vision" in t["result"]]
    if panels:
        with st.expander("Photo check · vision vs OCR"):
            for r in panels:
                st.markdown(f'**{r["artifact_id"]}** · {r["status"]}', unsafe_allow_html=True)
                st.markdown(photo_check(r), unsafe_allow_html=True)
    with st.expander(f"Steps · {len(res['tool_trace'])}"):
        for n, t in enumerate(res["tool_trace"], 1):
            args = ", ".join(f"{k}={v}" for k, v in t["args"].items() if v)
            st.markdown(f"**{n}. {TOOL_NAME.get(t['tool'], t['tool'])}** <span class='dim'>({args}, {t['ms']} ms)</span>",
                        unsafe_allow_html=True)
            st.json(t["result"], expanded=False)
        if g["safety_issues"]:
            st.markdown("**Safety scan notes**\n" + "\n".join(f"- {i}" for i in g["safety_issues"]))


# ------------------------------------------------------------------ views
if ss.view == "chat":
    if not ss.messages:                                                   # landing: centred box + scenarios
        st.markdown("<div class='hero'><h1>What's happening at the site?</h1>"
                    "<p>Describe the warning and attach the panel photo. Every answer comes with its sources.</p></div>",
                    unsafe_allow_html=True)
        with st.container(key="landing"):
            prompt = st.chat_input("Ask something about a tower warning, a site or a procedure…", key="landing_input",
                                   accept_file=True, file_type=["png", "jpg", "jpeg"])
            context_pills()
            if prompt:
                handle(prompt)
        with st.container(key="scenarios"):
            cols = st.columns(2, gap="small")
            for i, (title, question, site, panel) in enumerate(SCENARIOS):
                if cols[i % 2].button(f"Scenario {i + 1}  \n**{title}**", key=f"scn_{i}", width="stretch"):
                    ss.site = site
                    send(question, site, panel); st.rerun()
    else:                                                                 # conversation
        with st.container(key="thread"):
            context_pills()
            for i, m in enumerate(ss.messages):
                with st.chat_message(m["role"]):
                    if m["role"] == "user":
                        st.markdown(html.escape(m["content"]))
                        extra = " · ".join(x for x in [m.get("site"), m.get("panel") and f"🖼️ {m['panel']}"] if x)
                        if extra:
                            st.markdown(f"<div class='attach'>{extra}</div>", unsafe_allow_html=True)
                        if m.get("panel"):
                            st.image(str(core.BASE / PANELS[m["panel"]]["file_path"]), width=220)
                    elif m.get("error"):
                        st.error(m["error"])
                    else:
                        render_answer(m["result"], i)
            if ss.pending:
                text, site, panel = ss.pending
                ss.pending = None
                with st.chat_message("assistant"):
                    with st.status("Reading the photo, checking the references and the site history…", expanded=False) as status:
                        try:
                            warm_up()
                            res = core.ask(text, site, panel)
                            ss.messages.append({"role": "assistant", "result": res})
                            status.update(label=f"Done in {res['seconds']} s", state="complete")
                        except Exception as e:
                            ss.messages.append({"role": "assistant", "error":
                                f"The assistant couldn't finish: {type(e).__name__}: {str(e)[:250]}. "
                                "Check GOOGLE_API_KEY and the model names in LLM_MODELS."})
                            status.update(label="Something went wrong", state="error")
                st.rerun()
        prompt = st.chat_input("Ask a follow-up…", key="thread_input", accept_file=True, file_type=["png", "jpg", "jpeg"])
        if prompt:
            handle(prompt)

elif ss.view == "sites":
    st.markdown("<div class='page-head'><h1>Sites and history</h1><p>Every site in the register and its past incidents. "
                "These are records, not live readings.</p></div>", unsafe_allow_html=True)
    q = st.text_input("Search", placeholder="Site ID, region or model", label_visibility="collapsed")
    sites = pd.DataFrame(core.SITES.values())[["site_id", "equipment_model", "region", "site_type", "asset_id"]]
    if q:
        sites = sites[sites.apply(lambda r: q.lower() in " ".join(r.astype(str)).lower(), axis=1)]
    sitecard = st.container(key="sitecard")
    sel = sitecard.dataframe(sites.rename(columns={"site_id": "Site", "equipment_model": "Model", "region": "Region",
                                             "site_type": "Type", "asset_id": "Asset"}),
                       hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row", height=300)
    rows = sel.selection.rows if sel and sel.selection else []
    if rows:
        s = sites.iloc[rows[0]]
        inc = pd.DataFrame([r for r in core.INCIDENTS if r["site_id"] == s["site_id"]])
        st.write("")
        st.markdown(f"### {s['site_id']}")
        st.caption(f"{s['equipment_model']} · {s['region']} · {s['site_type']} · asset {s['asset_id']} · "
                   f"{len(inc)} incidents, {int((inc['status'] == 'Open').sum()) if len(inc) else 0} open")
        if len(inc):
            st.dataframe(inc[["incident_id", "observed_date", "warning_code", "recorded_reading", "recorded_finding", "status"]]
                         .rename(columns={"incident_id": "Incident", "observed_date": "Date", "warning_code": "Code",
                                          "recorded_reading": "Reading", "recorded_finding": "Finding", "status": "Status"}),
                         hide_index=True, width="stretch")
        if st.button(f"Ask about {s['site_id']}", key="cta"):
            new_chat(); ss.site = s["site_id"]; st.rerun()
    else:
        st.caption("Select a site to see its incident history.")

else:
    st.markdown("<div class='page-head'><h1>Reference library</h1><p>Panel layout diagrams and simulated field photos. "
                "Open a photo in the assistant to have it read and cross-checked.</p></div>", unsafe_allow_html=True)
    kind = st.segmented_control("Show", ["All", "Reference diagrams", "Field photos"], default="All", label_visibility="collapsed")
    items = [a for a in core.CATALOGUE.values() if kind in (None, "All")
             or (kind == "Reference diagrams") == (a["category"] == "reference_diagram")]
    for i in range(0, len(items), 3):
        st.write("")
        for col, a in zip(st.columns(3, gap="large"), items[i:i + 3]):
            with col:
                st.image(str(core.BASE / a["file_path"]))
                where = "Reference diagram" if a["category"] == "reference_diagram" else f"Field photo from {a['site_id']}"
                st.markdown(f"<div class='card-title'>{a['artifact_id']} · {a['equipment_model']}</div>"
                            f"<div class='card-sub'>{where}</div>", unsafe_allow_html=True)
                if a["category"] == "field_panel" and st.button("Ask about this photo", key=f"ask_{a['artifact_id']}", type="tertiary"):
                    new_chat(); ss.site, ss.panel = a["site_id"], a["artifact_id"]; st.rerun()
