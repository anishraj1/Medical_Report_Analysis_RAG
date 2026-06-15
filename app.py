import os
import json
import streamlit as st
import pandas as pd
from pathlib import Path

# =========================================================
# IMPORT YOUR MODULES
# =========================================================
from pdf_extract import extract_text
from parse_report import parse_report
from build_index import (
    load_documents,
    chunk_documents,
    build_chroma_index
)
from rag_query import (
    answer_query,
    summarize_report
)

# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(
    page_title="Medical Report Analyzer",
    page_icon="🩺",
    layout="wide"
)

# =========================================================
# HEALTHCARE PREMIUM CUSTOM CSS
# =========================================================
st.markdown("""
<style>
    /* App Canvas styling */
    .stApp {
        background-color: #F8FAFC;
    }
    
    /* Document container sizing and margin overrides */
    .block-container {
        padding-top: 2.5rem !important;
        padding-bottom: 3rem !important;
        max-width: 1200px !important;
    }
    
    /* Navigation Sidebar styling overrides */
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF !important;
        border-right: 1px solid #E2E8F0;
    }
    
    /* Typography Overrides */
    h1, h2, h3, .title-text {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Main Branding Header elements */
    .header-container {
        display: flex;
        align-items: center;
        gap: 16px;
        margin-bottom: 0.5rem;
    }
    
    .title-text {
        font-size: 34px;
        font-weight: 700;
        color: #1E293B;
        letter-spacing: -0.02em;
    }
    
    .subtitle-text {
        font-size: 16px;
        color: #64748B;
        margin-bottom: 2rem;
    }
    
    /* Modern Healthcare Metric Cards Styling */
    .metric-card {
        background-color: #FFFFFF;
        padding: 24px;
        border-radius: 16px;
        text-align: left;
        border: 1px solid #E2E8F0;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05), 0 2px 4px -1px rgba(0, 0, 0, 0.03);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.05), 0 4px 6px -2px rgba(0, 0, 0, 0.05);
    }
    
    .metric-title {
        font-size: 14px;
        font-weight: 600;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 8px;
    }
    
    .metric-value {
        font-size: 32px;
        font-weight: 700;
        color: #0F172A;
    }

    /* Condition pills inside metric headers */
    .status-pill {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 9999px;
        font-size: 14px;
        font-weight: 600;
    }
    .status-normal { background-color: #DCFCE7; color: #166534; }
    .status-moderate { background-color: #FEF3C7; color: #92400E; }
    .status-critical { background-color: #FEE2E2; color: #991B1B; }
    
    /* Insights & Summary Panels */
    .summary-box {
        background-color: #FFFFFF;
        padding: 28px;
        border-radius: 16px;
        border-left: 6px solid #2563EB;
        border-top: 1px solid #E2E8F0;
        border-right: 1px solid #E2E8F0;
        border-bottom: 1px solid #E2E8F0;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
        color: #334155;
        font-size: 16px;
        line-height: 1.7;
    }

    /* Feature List Design for Sidebar */
    .feature-item {
        display: flex;
        align-items: center;
        gap: 10px;
        padding: 10px 12px;
        border-radius: 8px;
        background-color: #F8FAFC;
        margin-bottom: 8px;
        border: 1px solid #E2E8F0;
        font-size: 14px;
        font-weight: 500;
        color: #475569;
    }
    
    /* Footer Styling */
    .footer {
        text-align: center;
        color: #94A3B8;
        font-size: 13px;
        margin-top: 60px;
        padding-top: 20px;
        border-top: 1px solid #E2E8F0;
        font-weight: 500;
    }

    /* Custom Streamlit component adjustments for better healthcare alignment */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: transparent;
    }

    .stTabs [data-baseweb="tab"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        padding: 10px 20px;
        border-radius: 8px 8px 0px 0px;
        font-weight: 600;
        color: #64748B;
    }

    .stTabs [aria-selected="true"] {
        background-color: #2563EB !important;
        color: #FFFFFF !important;
        border-color: #2563EB !important;
    }
</style>
""", unsafe_allow_html=True)

# =========================================================
# CREATE FOLDERS
# =========================================================
folders = [
    "uploaded_reports",
    "extracted_text",
    "parsed_reports",
    "chroma_db"
]
for folder in folders:
    os.makedirs(folder, exist_ok=True)

# =========================================================
# SESSION STATE
# =========================================================
if "messages" not in st.session_state:
    st.session_state.messages = []

# =========================================================
# SIDEBAR
# =========================================================
with st.sidebar:
    st.markdown(
        "<h2 style='color: #2563EB; font-weight: 700; margin-bottom: 0;'>🩺 MedAnalyzer AI</h2>", 
        unsafe_allow_html=True
    )
    st.markdown("<p style='color: #64748B; font-size: 13px;'>Clinical Decision Support Hub</p>", unsafe_allow_html=True)
    st.markdown("---")

    st.markdown("<p style='font-weight: 600; color: #1E293B; margin-bottom: 12px;'>Engine Pipeline Status</p>", unsafe_allow_html=True)
    
    features = [
        ("📄", "PDF Processing Engine"),
        ("🔍", "Intelligent Text Extraction"),
        ("🧬", "Clinical Schema Parsing"),
        ("📦", "ChromaDB Vector Indexing"),
        ("📝", "Generative AI Summarization"),
        ("💬", "Conversational RAG Chatbot")
    ]
    
    for icon, text in features:
        st.markdown(f"""
        <div class="feature-item">
            <span>{icon}</span>
            <span>{text}</span>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.warning("⚠️ **Disclaimer:** Educational validation engine framework. Standard validation protocols require full expert physician oversight.")

# =========================================================
# HEADER
# =========================================================
st.markdown("""
<div class="header-container">
    <div class="title-text">AI Medical Report Analyzer</div>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="subtitle-text">
    Advanced biomedical parsing workspace utilizing cross-referenced Retrieval-Augmented Generation (RAG) and Qwen language models.
</div>
""", unsafe_allow_html=True)

# =========================================================
# FILE UPLOAD WIDGET
# =========================================================
uploaded_file = st.file_uploader(
    "Drop medical records or digital reports here to initiate processing",
    type=["pdf"],
    label_visibility="collapsed"
)

# =========================================================
# MAIN DATA PROCESSING PIPELINE
# =========================================================
if uploaded_file is not None:

    # 1. Save Diagnostic Document File
    pdf_path = Path("uploaded_reports") / uploaded_file.name
    with open(pdf_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    # 2. Extract Document Text
    with st.spinner("Extracting multi-layer data matrices from PDF source..."):
        try:
            extracted_text, scanned_pages = extract_text(pdf_path)
        except Exception as e:
            st.error(f"Extraction Pipeline Failure: {e}")
            st.stop()

    if len(extracted_text.strip()) == 0:
        st.warning("⚠️ Text extraction returned an empty buffer. Please verify the structural composition of the PDF.")
        st.stop()

    # 3. Cache Extracted Plaintext
    txt_path = Path("extracted_text") / f"{pdf_path.stem}.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(extracted_text)

    # 4. Perform Structured Clinical Semantic Parsing
    with st.spinner("Parsing biometric profiles against standardized clinical taxonomies..."):
        try:
            parsed_values = parse_report(extracted_text)
        except Exception as e:
            st.error(f"Clinical Schema Parsing Error: {e}")
            st.stop()

    # 5. Cache Structured JSON Entity Output
    json_path = Path("parsed_reports") / f"{pdf_path.stem}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(parsed_values, f, indent=4)

    # 6. Initialize Vector Database Store Indices
    with st.spinner("Constructing high-dimensional relational vector index spaces..."):
        try:
            docs = load_documents()
            chunks = chunk_documents(docs)
            vectordb = build_chroma_index(chunks)
        except Exception as e:
            st.error(f"Vector Database Initialization Failure: {e}")
            st.stop()

    # 7. Generate Diagnostic Report Summarization Layer
    with st.spinner("Executing generative analytical review models..."):
        try:
            summary = summarize_report(extracted_text)
        except Exception as e:
            summary = f"Summary Engine Exception Encountered: {e}"

    # =====================================================
    # METRICS GRAPH PROCESSING LAYER
    # =====================================================
    total_tests = len(parsed_values)
    abnormal_count = 0

    for test, details in parsed_values.items():
        status = details.get("status", "").lower()
        if status in ["high", "low", "abnormal"]:
            abnormal_count += 1

    # Format localized health metrics indicators dynamically
    if abnormal_count <= 2:
        report_status = '<span class="status-pill status-normal">Normal</span>'
    elif abnormal_count <= 5:
        report_status = '<span class="status-pill status-moderate">Moderate Flag</span>'
    else:
        report_status = '<span class="status-pill status-critical">Critical Warning</span>'

    # =====================================================
    # DASHBOARD CARD LAYOUT METRICS
    # =====================================================
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Identified Parameters</div>
            <div class="metric-value" style="color: #2563EB;">{total_tests}</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Out-of-Range Flags</div>
            <div class="metric-value" style="color: {'#EF4444' if abnormal_count > 0 else '#22C55E'};">{abnormal_count}</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Risk Stratification Profile</div>
            <div style="margin-top: 12px;">{report_status}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # =====================================================
    # HEALTHCARE WORKSPACE TABS INTERFACE
    # =====================================================
    tab1, tab2, tab3 = st.tabs([
        "📊 Structured Clinical Findings",
        "📝 Generative AI Insight Review",
        "💬 Interactive RAG Consultation Workspace"
    ])

    # -----------------------------------------------------
    # TAB 1: DATA DATAFRAME VIEW
    # -----------------------------------------------------
    with tab1:
        st.markdown("<h3 style='color:#1E293B; font-size:20px; margin-bottom:15px;'>Extracted Biomarker Matrix</h3>", unsafe_allow_html=True)
        
        rows = []
        for test, details in parsed_values.items():
            rows.append({
                "Biomarker Parameter": test,
                "Observed Value": details.get("value"),
                "Measurement Unit": details.get("unit"),
                "Reference Threshold Status": details.get("status")
            })
        
        df = pd.DataFrame(rows)
        
        # Displaying data with built-in Streamlit styling matching the modern palette
        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

    # -----------------------------------------------------
    # TAB 2: SUMMARIZATION BOX
    # -----------------------------------------------------
    with tab2:
        st.markdown("<h3 style='color:#1E293B; font-size:20px; margin-bottom:15px;'>Diagnostic Insight Summary</h3>", unsafe_allow_html=True)
        st.markdown(f"""
        <div class="summary-box">
        {summary}
        </div>
        """, unsafe_allow_html=True)

    # -----------------------------------------------------
    # TAB 3: CHAT AREA CONTAINER
    # -----------------------------------------------------
    with tab3:
        st.markdown("<h3 style='color:#1E293B; font-size:20px; margin-bottom:5px;'>Conversational Inquiry Terminal</h3>", unsafe_allow_html=True)
        st.markdown("<p style='color:#64748B; font-size:14px; margin-bottom:20px;'>Query RAG engine knowledge graphs contextually aligned against this patient report data matrix.</p>", unsafe_allow_html=True)

        # Chat History Context
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        # User Prompt Interface Component
        query = st.chat_input("Ask about specific reference ranges, flags, or metabolic terms...")

        if query:
            st.session_state.messages.append({
                "role": "user",
                "content": query
            })
            with st.chat_message("user"):
                st.markdown(query)

            with st.chat_message("assistant"):
                with st.spinner("Traversing document segments & synthetically composing response..."):
                    try:
                        answer, docs = answer_query(query)
                    except Exception as e:
                        answer = f"RAG Exploration Failure: {e}"
                    st.markdown(answer)

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer
            })

# =========================================================
# EMPTY/AWAITING PRESENTATION STATE
# =========================================================
else:
    st.markdown("""
    <div style="background-color: #EFF6FF; border: 1px dashed #BFDBFE; padding: 40px; border-radius: 16px; text-align: center; margin-top: 2rem;">
        <span style="font-size: 40px;">📄</span>
        <h3 style="color: #1E40AF; margin-top: 15px; margin-bottom: 8px; font-size: 20px;">Awaiting Medical Input Document</h3>
        <p style="color: #1E3A8A; max-width: 500px; margin: 0 auto; font-size: 14px; opacity: 0.8;">
            Please drag and drop or browse to submit an electronic lab panel or structured record compilation in standard PDF formatting.
        </p>
    </div>
    """, unsafe_allow_html=True)

# =========================================================
# FOOTER
# =========================================================
st.markdown("""
<div class="footer">
    Enterprise Ecosystem Infrastructure Validation Workspace • Streamlit • ChromaDB • Qwen Deep Clinical Models • LangChain Architecture
</div>
""", unsafe_allow_html=True)