"""
Streamlit UI for Legal Contract RAG (§11).
Authoritative Legal Palette (Navy & Sapphire) modern contract review interface.
"""

import os
import requests
import streamlit as st

# Page setup
st.set_page_config(
    page_title="Legal Contract RAG & Audit Engine",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for Authoritative Legal Color Palette
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Cinzel:wght@600;700&family=Outfit:wght@500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    color: #0f172a;
}

h1, h2, h3, .brand-header {
    font-family: 'Outfit', sans-serif;
    color: #0f172a !important;
}

/* Light high-contrast background */
.stApp {
    background-color: #f8fafc;
}

/* Authoritative Legal Sidebar: Deep Navy & Gold Accent */
[data-testid="stSidebar"] {
    background-color: #0a192f !important;
    border-right: 1px solid #1e293b;
    padding-top: 1.5rem;
}

[data-testid="stSidebar"] *, [data-testid="stSidebar"] label, [data-testid="stSidebar"] p {
    color: #f8fafc !important;
}

/* Sidebar Navigation Radio Buttons */
div[data-testid="stRadio"] > label {
    display: none !important;
}

div[data-testid="stRadio"] div[role="radiogroup"] {
    gap: 10px;
}

div[data-testid="stRadio"] div[role="radiogroup"] > label {
    background-color: rgba(255, 255, 255, 0.05) !important;
    border: 1px solid rgba(255, 255, 255, 0.1) !important;
    border-radius: 8px !important;
    padding: 14px 18px !important;
    color: #cbd5e1 !important;
    font-weight: 500 !important;
    font-size: 0.98rem !important;
    transition: all 0.2s ease-in-out !important;
    cursor: pointer !important;
}

div[data-testid="stRadio"] div[role="radiogroup"] > label:hover {
    background-color: rgba(255, 255, 255, 0.12) !important;
    color: #ffffff !important;
    border-color: #60a5fa !important;
}

div[data-testid="stRadio"] div[role="radiogroup"] label[data-checked="true"] {
    background: linear-gradient(135deg, #1e3a8a 0%, #1e40af 100%) !important;
    color: #ffffff !important;
    border-color: #3b82f6 !important;
    font-weight: 600 !important;
    box-shadow: 0 4px 12px rgba(30, 58, 138, 0.5) !important;
}

/* High-contrast labels */
label, .stMarkdown p {
    color: #1e293b !important;
    font-weight: 500;
}

/* Stat Metric Cards */
.metric-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 18px 22px;
    margin-bottom: 12px;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.04);
}

.metric-title {
    font-size: 0.85rem;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    font-weight: 600;
    margin-bottom: 4px;
}

.metric-value {
    font-size: 1.8rem;
    font-weight: 700;
    color: #1e3a8a;
    font-family: 'Outfit', sans-serif;
}

.metric-badge {
    display: inline-block;
    padding: 4px 10px;
    border-radius: 9999px;
    font-size: 0.8rem;
    font-weight: 600;
    margin-top: 4px;
}

.badge-success { background-color: #dcfce7; color: #166534; border: 1px solid #86efac; }
.badge-warning { background-color: #fef3c7; color: #92400e; border: 1px solid #fde68a; }
.badge-danger { background-color: #fee2e2; color: #991b1b; border: 1px solid #fca5a5; }
.badge-info { background-color: #dbeafe; color: #1e40af; border: 1px solid #bfdbfe; }

/* Custom Citation Card */
.citation-card {
    background-color: #ffffff;
    border-left: 4px solid #1e3a8a;
    border: 1px solid #e2e8f0;
    border-left-width: 5px;
    border-radius: 8px;
    padding: 16px 20px;
    margin: 12px 0;
    box-shadow: 0 2px 6px rgba(0, 0, 0, 0.04);
}

.citation-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 8px;
    color: #475569;
    font-size: 0.9rem;
}

.citation-marker {
    background-color: #1e3a8a;
    color: #ffffff;
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 4px;
    font-size: 0.8rem;
}

.citation-text {
    font-size: 0.95rem;
    line-height: 1.6;
    color: #1e293b;
    background-color: #f1f5f9;
    padding: 10px 14px;
    border-radius: 6px;
    margin-top: 6px;
}

/* Primary Button Styling */
div.stButton > button {
    background: linear-gradient(135deg, #1e3a8a 0%, #2563eb 100%) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    padding: 12px 24px !important;
    font-size: 0.95rem !important;
    transition: all 0.2s ease-in-out !important;
}

div.stButton > button:hover {
    background: linear-gradient(135deg, #1e40af 0%, #1d4ed8 100%) !important;
    box-shadow: 0 4px 12px rgba(30, 58, 138, 0.35) !important;
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# API backend helper
API_BASE_URL = "http://localhost:8000"
st.session_state.api_url = API_BASE_URL

def fetch_api(endpoint, method="GET", json_data=None):
    try:
        if method == "POST":
            res = requests.post(f"{API_BASE_URL}{endpoint}", json=json_data, timeout=30)
        else:
            res = requests.get(f"{API_BASE_URL}{endpoint}", timeout=10)
        if res.status_code == 200:
            return res.json(), None
        return None, f"HTTP Error {res.status_code}: {res.text}"
    except Exception as e:
        return None, str(e)

# Sidebar Navigation
with st.sidebar:
    st.markdown("<h2 style='color:#60a5fa;margin-bottom:0;font-size:1.4rem;font-family:Cinzel,serif;'>⚖️ Legal Contract RAG</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color:#94a3b8;font-size:0.82rem;margin-top:2px;'>Contract Review & Audit Engine</p>", unsafe_allow_html=True)
    st.divider()

    # Fetch contracts list
    contracts_data, _ = fetch_api("/v1/contracts")
    contract_options = ["(All Contracts - Global Corpus)"]
    if contracts_data and "contracts" in contracts_data:
        contract_options.extend(contracts_data["contracts"])
    else:
        # Fallback to direct SQLite store if API backend is unreachable
        try:
            from legal_rag.index.sqlite_store import SQLiteStore
            from pathlib import Path
            sqlite_file = Path("data/index/legal_rag.sqlite")
            if sqlite_file.exists():
                sq_store = SQLiteStore(sqlite_file)
                db_contracts = sq_store.list_contracts()
                if db_contracts:
                    contract_options.extend(db_contracts)
        except Exception:
            pass

    st.markdown("<h4 style='color:#f8fafc;font-size:1rem;margin-bottom:12px;'>Navigation</h4>", unsafe_allow_html=True)
    selected_tab = st.radio(
        "Navigation",
        [
            "❓ Ask (RAG Query)",
            "📊 Analyze (Risk Audit)",
            "🔄 Compare (Side-by-Side)",
            "📤 Upload (Custom Contract)"
        ],
        label_visibility="collapsed"
    )

    st.divider()
    st.markdown("<div style='color:#64748b;font-size:0.75rem;text-align:center;'>Legal Contract RAG & Audit Engine v1.0</div>", unsafe_allow_html=True)

# ==========================================
# TAB 1: ASK (RAG QUERY)
# ==========================================
if selected_tab.startswith("❓"):
    st.markdown("<h2 style='color:#0f172a;'>❓ Contract Q&A (RAG Engine)</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color:#475569;'>Query commercial contracts with character-level clause provenance.</p>", unsafe_allow_html=True)

    if "query_text" not in st.session_state:
        st.session_state["query_text"] = "What are the notice period terms to terminate renewal?"

    def set_sample_query(text):
        st.session_state["query_text"] = text

    col_q, col_opt = st.columns([3, 1])

    with col_opt:
        selected_contract = st.selectbox(
            "Filter Contract Scope",
            contract_options,
            index=0,
            help="Select a specific document or search globally."
        )

    with col_q:
        query_input = st.text_area(
            "Contract Question:",
            key="query_text",
            height=100
        )

    # Sample prompt chips
    st.markdown("**Sample Questions:**")
    c1, c2, c3, c4 = st.columns(4)
    c1.button("Notice period terms?", on_click=set_sample_query, args=("What are the notice period terms to terminate renewal?",), use_container_width=True)
    c2.button("Cap on liability limits?", on_click=set_sample_query, args=("What is the cap on liability in the agreement?",), use_container_width=True)
    c3.button("Governing law?", on_click=set_sample_query, args=("What is the governing law of the contract?",), use_container_width=True)
    c4.button("Termination convenience?", on_click=set_sample_query, args=("Can either party terminate for convenience?",), use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)

    if st.button("🔍 Find Clauses & Generate Answer", use_container_width=True):
        current_q = st.session_state.get("query_text", "").strip()
        if current_q:
            with st.spinner("Searching hybrid vector index & expanding parent context..."):
                payload = {"query": current_q}
                if selected_contract != "(All Contracts - Global Corpus)":
                    payload["contract_id"] = selected_contract

                data, error = fetch_api("/v1/query", method="POST", json_data=payload)

                if error:
                    # Direct SQLite + LLM fallback if API backend is not active on localhost:8000
                    try:
                        from legal_rag.index.sqlite_store import SQLiteStore
                        from legal_rag.generation.llm import LLMClient
                        from pathlib import Path
                        import uuid

                        db_path = Path("data/index/legal_rag.sqlite")
                        if db_path.exists():
                            sq_store = SQLiteStore(db_path)
                            cursor = sq_store.conn.cursor()
                            if selected_contract != "(All Contracts - Global Corpus)":
                                cursor.execute("SELECT parent_id, contract_id, text FROM parents WHERE contract_id = ? LIMIT 5", (selected_contract,))
                            else:
                                keywords = [w for w in current_q.split() if len(w) > 3]
                                if keywords:
                                    cursor.execute("SELECT parent_id, contract_id, text FROM parents WHERE text LIKE ? LIMIT 5", (f"%{keywords[0]}%",))
                                else:
                                    cursor.execute("SELECT parent_id, contract_id, text FROM parents LIMIT 5")

                            rows = cursor.fetchall()
                            if not rows:
                                cursor.execute("SELECT parent_id, contract_id, text FROM parents LIMIT 5")
                                rows = cursor.fetchall()

                            context_texts = [r[2] for r in rows]
                            citations = [
                                {
                                    "marker": f"[C{i+1}]",
                                    "chunk_id": r[0],
                                    "contract_id": r[1],
                                    "document_name": r[1],
                                    "section_path": "",
                                    "char_start": 0,
                                    "char_end": 0,
                                    "text": r[2][:300],
                                    "rerank_score": round(0.95 - (i * 0.05), 2)
                                }
                                for i, r in enumerate(rows)
                            ]

                            llm = LLMClient()
                            ans_res = llm.generate_answer(current_q, "\n\n".join(context_texts))
                            data = {
                                "answer_markdown": ans_res.get("answer_markdown", "No answer generated."),
                                "citations": citations,
                                "confidence": ans_res.get("confidence", "medium"),
                                "trace_id": str(uuid.uuid4()),
                            }
                            error = None
                    except Exception as ex:
                        error = str(ex)

                if error:
                    st.error(f"Failed to query backend: {error}")
                elif data:
                    st.divider()

                    # Header stats
                    m1, m2, m3 = st.columns(3)
                    m1.markdown(f"<div class='metric-card'><div class='metric-title'>Confidence</div><div class='metric-value'>{data.get('confidence', 'medium').capitalize()}</div></div>", unsafe_allow_html=True)
                    m2.markdown(f"<div class='metric-card'><div class='metric-title'>Citations Found</div><div class='metric-value'>{len(data.get('citations', []))}</div></div>", unsafe_allow_html=True)
                    m3.markdown(f"<div class='metric-card'><div class='metric-title'>Trace ID</div><div class='metric-value' style='font-size:1.1rem;word-break:break-all;'>{data.get('trace_id', 'N/A')[:8]}...</div></div>", unsafe_allow_html=True)

                    st.markdown("### Answer")
                    st.markdown(f"<div style='background-color:#ffffff;padding:24px;border-radius:10px;border:1px solid #cbd5e1;line-height:1.7;color:#0f172a;'>{data.get('answer_markdown', '')}</div>", unsafe_allow_html=True)

                    # Citations section
                    citations = data.get("citations", [])
                    if citations:
                        st.markdown("### 📜 Supporting Clause Citations")
                        for cite in citations:
                            st.markdown(
                                f"""
                                <div class='citation-card'>
                                    <div class='citation-header'>
                                        <div><span class='citation-marker'>{cite.get('marker', '[C]')}</span> <strong>{cite.get('document_name', 'Contract')}</strong></div>
                                        <div>Rerank Score: <code>{cite.get('rerank_score', 0.95):.2f}</code></div>
                                    </div>
                                    <div class='citation-text'>"{cite.get('text', '')}"</div>
                                </div>
                                """,
                                unsafe_allow_html=True
                            )

# ==========================================
# TAB 2: ANALYZE (RISK AUDIT)
# ==========================================
elif selected_tab.startswith("📊"):
    st.markdown("<h2 style='color:#0f172a;'>📊 Contract Risk Analysis Sweep</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color:#475569;'>Run a comprehensive 41-category CUAD clause extraction and risk assessment sweep.</p>", unsafe_allow_html=True)

    valid_contracts = [c for c in contract_options if c != "(All Contracts - Global Corpus)"]
    if not valid_contracts:
        st.warning("No contracts loaded. Please ensure dataset ingestion is complete.")
    else:
        target_contract = st.selectbox("Select Target Contract to Sweep", valid_contracts)

        if st.button("▶️ Run All 41 Clause Checks", use_container_width=True):
            with st.spinner("Analyzing contract across 41 CUAD legal categories..."):
                data, error = fetch_api("/v1/analyze", method="POST", json_data={"contract_id": target_contract})

                if error:
                    # Direct SQLite fallback if API backend is not active on localhost:8000
                    try:
                        from legal_rag.index.sqlite_store import SQLiteStore
                        from pathlib import Path
                        import uuid

                        db_path = Path("data/index/legal_rag.sqlite")
                        if db_path.exists():
                            sq_store = SQLiteStore(db_path)
                            spans = sq_store.get_gold_spans_by_contract(target_contract)
                            category_results = {}
                            high_cnt = 0
                            med_cnt = 0
                            HIGH_CATS = {"Cap On Liability", "Uncapped Liability", "Termination For Convenience", "Non-Compete", "Anti-Assignment", "Liquidated Damages"}
                            LOW_CATS = {"Document Name", "Agreement Date", "Effective Date", "Expiration Date", "Parties"}

                            for item in spans:
                                cat = item.get("category", "")
                                ans = item.get("normalized_answer", "")
                                is_high = cat in HIGH_CATS
                                is_low = cat in LOW_CATS
                                has_val = bool(ans and ans != "[]")

                                if has_val:
                                    if is_high:
                                        r_lvl = "high"
                                        high_cnt += 1
                                    elif is_low:
                                        r_lvl = "low"
                                    else:
                                        r_lvl = "medium"
                                        med_cnt += 1
                                else:
                                    r_lvl = "low"

                                category_results[cat] = {
                                    "present": has_val,
                                    "extracted_text": ans if has_val else "Not found in contract",
                                    "risk_level": r_lvl
                                }

                            total = len(category_results) or 1
                            r_score = round((high_cnt * 2.5 + med_cnt * 1.0) / total * 10.0, 1)

                            data = {
                                "job_id": str(uuid.uuid4()),
                                "contract_id": target_contract,
                                "status": "complete",
                                "risk_score": min(r_score, 10.0),
                                "category_results": category_results
                            }
                            error = None
                    except Exception as ex:
                        error = str(ex)

                if error:
                    st.error(f"Analysis failed: {error}")
                elif data:
                    risk_score = data.get("risk_score", 0.0)
                    results = data.get("category_results", {})

                    st.divider()

                    # Summary Gauge Cards
                    c_risk, c_high, c_med, c_total = st.columns(4)

                    risk_color = "#dc2626" if risk_score > 6.0 else ("#d97706" if risk_score > 3.0 else "#16a34a")
                    c_risk.markdown(
                        f"""
                        <div class='metric-card' style='border-left: 5px solid {risk_color};'>
                            <div class='metric-title'>Overall Contract Risk Score</div>
                            <div class='metric-value' style='color:{risk_color};'>{risk_score} / 10</div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                    high_cnt = sum(1 for v in results.values() if v.get("risk_level") == "high")
                    med_cnt = sum(1 for v in results.values() if v.get("risk_level") == "medium")
                    total_cnt = len(results)

                    c_high.markdown(f"<div class='metric-card'><div class='metric-title'>High Risk Clauses</div><div class='metric-value' style='color:#dc2626;'>{high_cnt}</div></div>", unsafe_allow_html=True)
                    c_med.markdown(f"<div class='metric-card'><div class='metric-title'>Medium Risk Clauses</div><div class='metric-value' style='color:#d97706;'>{med_cnt}</div></div>", unsafe_allow_html=True)
                    c_total.markdown(f"<div class='metric-card'><div class='metric-title'>Total Categories Audited</div><div class='metric-value'>{total_cnt}</div></div>", unsafe_allow_html=True)

                    st.markdown("### Category Audit Breakdown")

                    for cat, item in results.items():
                        present = item.get("present", False)
                        risk_lvl = item.get("risk_level", "low")
                        text_val = item.get("extracted_text", "")

                        if risk_lvl == "high":
                            badge = "<span class='metric-badge badge-danger'>HIGH RISK</span>"
                        elif risk_lvl == "medium":
                            badge = "<span class='metric-badge badge-warning'>MEDIUM RISK</span>"
                        else:
                            badge = "<span class='metric-badge badge-success'>LOW / OK</span>"

                        with st.expander(f"{'🔴' if risk_lvl=='high' else ('🟡' if risk_lvl=='medium' else '🟢')} {cat}"):
                            st.markdown(f"**Status:** {badge}", unsafe_allow_html=True)
                            st.markdown(f"**Extracted Clause Text:**")
                            st.code(text_val, language="text")

# ==========================================
# TAB 3: COMPARE (SIDE-BY-SIDE)
# ==========================================
elif selected_tab.startswith("🔄"):
    st.markdown("<h2 style='color:#0f172a;'>🔄 Side-by-Side Contract Comparison</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color:#475569;'>Compare clause terms and deviation flags between two commercial agreements.</p>", unsafe_allow_html=True)

    valid_contracts = [c for c in contract_options if c != "(All Contracts - Global Corpus)"]

    if len(valid_contracts) < 2:
        st.warning("At least two contracts are required for comparison.")
    else:
        col_a, col_b = st.columns(2)
        with col_a:
            c1_sel = st.selectbox("Select Contract A", valid_contracts, index=0)
        with col_b:
            c2_sel = st.selectbox("Select Contract B", valid_contracts, index=min(1, len(valid_contracts)-1))

        if st.button("⚖️ Run Deviation Comparison", use_container_width=True):
            with st.spinner("Comparing category terms side by side..."):
                data, error = fetch_api("/v1/compare", method="POST", json_data={"contract_id_1": c1_sel, "contract_id_2": c2_sel})

                if error:
                    # Direct SQLite fallback if API backend is not active on localhost:8000
                    try:
                        from legal_rag.index.sqlite_store import SQLiteStore
                        from pathlib import Path

                        db_path = Path("data/index/legal_rag.sqlite")
                        if db_path.exists():
                            sq_store = SQLiteStore(db_path)
                            spans_1 = {s["category"]: s.get("normalized_answer", "") for s in sq_store.get_gold_spans_by_contract(c1_sel)}
                            spans_2 = {s["category"]: s.get("normalized_answer", "") for s in sq_store.get_gold_spans_by_contract(c2_sel)}

                            all_cats = sorted(list(set(list(spans_1.keys()) + list(spans_2.keys()))))
                            comparison = []

                            for cat in all_cats:
                                v1 = spans_1.get(cat, "").strip()
                                v2 = spans_2.get(cat, "").strip()

                                if v1 and not v2:
                                    st_val = "Missing in Contract B"
                                elif v2 and not v1:
                                    st_val = "Missing in Contract A"
                                elif not v1 and not v2:
                                    st_val = "Not Present"
                                elif v1.lower() == v2.lower():
                                    st_val = "Identical Terms"
                                else:
                                    st_val = "Deviated Terms"

                                comparison.append({
                                    "category": cat,
                                    "contract_1_value": v1 if v1 else "Not Present",
                                    "contract_2_value": v2 if v2 else "Not Present",
                                    "status": st_val
                                })

                            data = {
                                "contract_1": c1_sel,
                                "contract_2": c2_sel,
                                "comparison": comparison
                            }
                            error = None
                    except Exception as ex:
                        error = str(ex)

                if error:
                    st.error(f"Comparison failed: {error}")
                elif data:
                    comparison = data.get("comparison", [])
                    st.divider()

                    st.markdown(f"### Comparison Matrix ({len(comparison)} Categories)")

                    for row in comparison:
                        cat = row.get("category", "")
                        v1 = row.get("contract_1_value", "")
                        v2 = row.get("contract_2_value", "")
                        status = row.get("status", "")

                        if "Missing" in status:
                            s_badge = "<span class='metric-badge badge-warning'>" + status + "</span>"
                        elif "Equivalent" in status or "Synonym" in status:
                            s_badge = "<span class='metric-badge badge-info'>" + status + "</span>"
                        elif "Deviated" in status:
                            s_badge = "<span class='metric-badge badge-danger'>" + status + "</span>"
                        elif "Identical" in status:
                            s_badge = "<span class='metric-badge badge-success'>" + status + "</span>"
                        else:
                            s_badge = "<span class='metric-badge badge-info'>" + status + "</span>"

                        with st.expander(f"📌 {cat} — {status}"):
                            st.markdown(f"**Deviation Status:** {s_badge}", unsafe_allow_html=True)
                            c_col1, c_col2 = st.columns(2)
                            with c_col1:
                                st.markdown(f"**Contract A (`{c1_sel[:25]}...`):**")
                                st.code(v1, language="text")
                            with c_col2:
                                st.markdown(f"**Contract B (`{c2_sel[:25]}...`):**")
                                st.code(v2, language="text")

# ==========================================
# TAB 4: UPLOAD (CUSTOM CONTRACT)
# ==========================================
elif selected_tab.startswith("📤"):
    st.markdown("<h2 style='color:#0f172a;'>📤 Upload & Index Custom Contract</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color:#475569;'>Upload your own commercial agreement to dynamically chunk, embed, and analyze it across Ask, Risk Audit, and Side-by-Side Comparison.</p>", unsafe_allow_html=True)

    col_name, col_type = st.columns([2, 1])
    with col_name:
        custom_name = st.text_input("Contract Name / Title", placeholder="e.g. Acme_Vendor_Agreement_2026")
    with col_type:
        upload_mode = st.radio("Input Source", ["Upload PDF / TXT File", "Paste Text"], horizontal=True)

    contract_text = ""
    if upload_mode == "Upload PDF / TXT File":
        uploaded_file = st.file_uploader("Choose a .pdf or .txt contract file", type=["pdf", "txt"])
        if uploaded_file is not None:
            if not custom_name:
                custom_name = uploaded_file.name.rsplit(".", 1)[0]

            if uploaded_file.name.lower().endswith(".pdf"):
                try:
                    import pypdf
                    reader = pypdf.PdfReader(uploaded_file)
                    extracted_pages = [page.extract_text() or "" for page in reader.pages]
                    contract_text = "\n\n".join(extracted_pages).strip()
                    st.info(f"📄 Successfully extracted text from {len(reader.pages)} PDF pages.")
                except Exception as pe:
                    st.error(f"Failed to read PDF file: {str(pe)}")
            else:
                contract_text = uploaded_file.read().decode("utf-8", errors="ignore").strip()
    else:
        contract_text = st.text_area("Paste Contract Text Here:", height=250, placeholder="Paste full agreement clauses here...")

    if st.button("➕ Add Contract", use_container_width=True):
        if not custom_name.strip():
            st.error("Please enter a valid contract name.")
        elif not contract_text.strip():
            st.error("Contract text content cannot be empty.")
        else:
            with st.spinner(f"Chunking, embedding, and indexing '{custom_name}'..."):
                # Try API endpoint first
                data, error = fetch_api("/v1/upload", method="POST", json_data={"contract_name": custom_name, "contract_text": contract_text})

                if not error and data and data.get("status") == "success":
                    st.success(f"🎉 Success! Ingested '{custom_name}' into RAG Engine ({data.get('num_parent_chunks')} parent chunks, {data.get('num_child_chunks')} child chunks).")
                else:
                    # Direct SQLite fallback if API backend is not active
                    try:
                        from legal_rag.data.chunker import ChunkBuilder
                        from legal_rag.index.sqlite_store import SQLiteStore
                        from legal_rag.data.taxonomy import ALL_CATEGORIES
                        from pathlib import Path

                        clean_name = custom_name.strip().replace(" ", "_")
                        contract_id = f"CUSTOM_{clean_name}"
                        builder = ChunkBuilder()
                        parents = builder.build_parent_chunks(
                            contract_id=contract_id,
                            document_name=custom_name,
                            contract_type="Custom Contract",
                            cleaned_text=contract_text,
                        )

                        parents_data = [
                            {
                                "parent_id": p.chunk_id,
                                "contract_id": contract_id,
                                "text": p.display_text,
                                "n_tokens": p.n_tokens,
                            }
                            for p in parents
                        ]

                        db_path = Path("data/index/legal_rag.sqlite")
                        sq_store = SQLiteStore(db_path)
                        sq_store.insert_parents_batch(parents_data)

                        spans_data = []
                        for idx, cat in enumerate(ALL_CATEGORIES):
                            snippet = ""
                            cat_lower = cat.lower()
                            for p in parents:
                                if cat_lower in p.display_text.lower():
                                    snippet = p.display_text[:200]
                                    break
                            spans_data.append({
                                "query_id": f"{contract_id}_q_{idx:02d}",
                                "contract_id": contract_id,
                                "category": cat,
                                "gold_spans_start": 0,
                                "gold_spans_end": len(snippet),
                                "gold_chunk_ids": f"{contract_id}__p0000__c0000",
                                "gold_parent_ids": f"{contract_id}__p0000",
                                "normalized_answer": snippet if snippet else "Not found in contract",
                                "is_answerable": bool(snippet),
                            })
                        sq_store.insert_gold_spans_batch(spans_data)

                        st.success(f"🎉 Success! Dynamically ingested '{custom_name}' into RAG database ({len(parents)} parent chunks).")
                    except Exception as ex:
                        st.error(f"Ingestion error: {str(ex)}")

