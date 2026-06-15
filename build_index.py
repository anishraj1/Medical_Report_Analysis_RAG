import os
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

# -----------------------------
# CONFIG
# -----------------------------

TEXT_FOLDER = "extracted_text"

CHROMA_DB_DIR = "chroma_db"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100


# -----------------------------
# LOAD DOCUMENTS
# -----------------------------

def load_documents():

    documents = []

    txt_files = list(
        Path(TEXT_FOLDER).glob("*.txt")
    )

    print(f"Found {len(txt_files)} reports")

    for txt_file in txt_files:

        with open(
            txt_file,
            "r",
            encoding="utf-8"
        ) as f:

            text = f.read()

        documents.append(
            Document(
                page_content=text,
                metadata={
                    "report_id": txt_file.stem,
                    "source": txt_file.name
                }
            )
        )

    return documents


# -----------------------------
# CHUNKING
# -----------------------------

def chunk_documents(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    chunks = splitter.split_documents(
        documents
    )

    print(f"Created {len(chunks)} chunks")

    return chunks


# -----------------------------
# EMBEDDINGS
# -----------------------------

def create_embedding_model():

    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL
    )


# -----------------------------
# VECTOR DB
# -----------------------------

def build_chroma_index(chunks):

    embeddings = create_embedding_model()

    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DB_DIR
    )

    vectordb.persist()

    print(
        f"Vector DB saved to {CHROMA_DB_DIR}"
    )

    return vectordb


# -----------------------------
# SEARCH TEST
# -----------------------------

def test_search(vectordb):

    query = "What is the patient's LDL value?"

    results = vectordb.similarity_search(
        query,
        k=3
    )

    print("\n")
    print("=" * 80)
    print("SEARCH RESULTS")
    print("=" * 80)

    for i, doc in enumerate(results, start=1):

        print(f"\nResult {i}")
        print("-" * 40)

        print(
            "Source:",
            doc.metadata["source"]
        )

        print(
            doc.page_content[:500]
        )


# -----------------------------
# MAIN
# -----------------------------

def main():

    docs = load_documents()

    chunks = chunk_documents(docs)

    vectordb = build_chroma_index(
        chunks
    )

    test_search(vectordb)

    print("\nDone")


if __name__ == "__main__":
    main()