# 🩺 Medical Report Analysis & RAG-Based Clinical Assistant

## Overview

Medical Report Analysis & RAG-Based Clinical Assistant is an AI-powered system that automatically processes laboratory reports, extracts clinical parameters, performs intelligent analysis, generates patient-friendly summaries, and enables conversational question-answering using Retrieval-Augmented Generation (RAG).

The system combines PDF processing, information extraction, vector databases, embeddings, and Large Language Models (LLMs) to create an interactive clinical report assistant.

---

# Features

## 📄 PDF Report Processing

* Upload laboratory reports in PDF format
* Automatic text extraction
* Support for multiple report types:

  * Complete Blood Count (CBC)
  * Lipid Profile
  * Thyroid Function Test
  * Liver Function Test
  * Kidney Function Test
  * HbA1c Reports

---

## 🔬 Clinical Parameter Extraction

Automatically identifies:

* Hemoglobin
* RBC Count
* WBC Count
* Platelet Count
* Cholesterol Levels
* LDL / HDL
* Triglycerides
* HbA1c
* TSH, T3, T4
* Liver Biomarkers
* Kidney Biomarkers

Each parameter is classified as:

* Normal
* High
* Low

based on predefined clinical reference ranges.

---

## 🧠 Retrieval-Augmented Generation (RAG)

The system uses:

* Sentence Transformers Embeddings
* ChromaDB Vector Store
* Qwen 2.5 Instruct LLM

to provide contextual question answering directly from uploaded reports.

Example:

User:

"What is the patient's LDL value?"

System:

"The LDL value is 189 mg/dL, which is above the recommended range."

---

## 📊 Clinical Summary Generation

Automatically generates:

* Simplified report interpretation
* Abnormal findings
* Clinical significance
* Lifestyle recommendations

for patients and healthcare professionals.

---

# System Architecture

```text
PDF Report
     │
     ▼
Text Extraction
     │
     ▼
Clinical Parameter Parsing
     │
     ▼
Chunking
     │
     ▼
Embedding Generation
     │
     ▼
ChromaDB Vector Store
     │
     ▼
Retriever
     │
     ▼
Qwen 2.5 LLM
     │
     ▼
Summary + Question Answering
```

---

# Technology Stack

## Frontend

* Streamlit

## Backend

* Python 3.11

## NLP & AI

* Transformers
* Sentence Transformers
* Qwen 2.5 Instruct

## Vector Database

* ChromaDB

## Deep Learning

* PyTorch (CUDA Enabled)

## PDF Processing

* PyMuPDF (fitz)

---

# Project Structure

```text
Medical_Report/
│
├── app.py
│
├── pdf_extract.py
├── parse_report.py
├── build_index.py
├── rag_query.py
│
├── uploaded_reports/
├── extracted_text/
├── parsed_reports/
├── chroma_db/
│
├── requirements.txt
│
└── README.md
```

---

# Installation

## Clone Repository

```bash
git clone <repository-url>
cd Medical_Report
```

## Create Virtual Environment

```bash
python -m venv medicalenv
```

### Windows

```bash
medicalenv\Scripts\activate
```

### Linux / Mac

```bash
source medicalenv/bin/activate
```

---

# Install Dependencies

```bash
pip install -r requirements.txt
```

---

# Download Qwen Model

The project uses:

```text
Qwen/Qwen2.5-1.5B-Instruct
```

The model will automatically download during the first run.

---

# Running the Application

Start Streamlit:

```bash
streamlit run app.py
```

Open:

```text
http://localhost:8501
```

---

# Workflow

### Step 1

Upload a medical report PDF.

### Step 2

Extract report text automatically.

### Step 3

Identify biomarkers and clinical parameters.

### Step 4

Generate embeddings and store them in ChromaDB.

### Step 5

Generate a patient-friendly summary.

### Step 6

Ask questions about the report using the RAG chatbot.

---

# Example Questions

```text
What is the patient's LDL value?

Is the patient's cholesterol high?

Are there any abnormal CBC findings?

What does elevated MCHC indicate?

Summarize the report in simple language.
```

---

# Performance

Test Environment:

* GPU: NVIDIA RTX 3050 Laptop GPU (4GB VRAM)
* CUDA: 13.3
* Python: 3.11
* PyTorch: CUDA Enabled

Results:

* Real-time PDF parsing
* Fast vector retrieval
* GPU-accelerated inference
* Low-memory local deployment

---

# Future Enhancements

* OCR support for scanned reports
* Multi-report longitudinal analysis
* Clinical trend visualization
* FHIR integration
* Hospital Information System (HIS) integration
* Multi-language report explanation
* Doctor recommendation engine

---

# Research Contributions

This project demonstrates the practical integration of:

* Information Extraction
* Retrieval-Augmented Generation (RAG)
* Clinical NLP
* Vector Databases
* Local LLM Deployment

for intelligent healthcare document understanding.

---

# License

This project is developed for educational and research purposes.

---

# Author

Anish Raj

AI/ML Project – Medical Report Analysis & Clinical Assistant
