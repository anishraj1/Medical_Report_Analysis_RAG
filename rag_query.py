import torch
import chromadb

from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM

# ==================================================
# CONFIG
# ==================================================

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
CHROMA_DB_PATH = "./chroma_db"
TOP_K = 3

# ==================================================
# LOAD EMBEDDING MODEL
# ==================================================

print("Loading embedding model...")

embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

print("Embedding model loaded.")

# ==================================================
# LOAD CHROMADB
# ==================================================

print("Loading ChromaDB...")

client = chromadb.PersistentClient(
    path=CHROMA_DB_PATH
)

collections = client.list_collections()

if len(collections) == 0:
    raise Exception(
        "No collections found in ChromaDB. "
        "Run build_index.py first."
    )

collection_name = collections[0].name

print(f"Using collection: {collection_name}")

collection = client.get_collection(
    name=collection_name
)

print("ChromaDB loaded.")

# ==================================================
# LOAD QWEN MODEL
# ==================================================

print("Loading Qwen model...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16,
    device_map="auto"
)

print("Qwen loaded.")

# ==================================================
# RETRIEVE RELEVANT CHUNKS
# ==================================================

def retrieve_context(query):
    query_embedding = embedding_model.encode(
        query
    ).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=TOP_K
    )

    documents = results["documents"][0]

    context = "\n\n".join(documents)

    return context, documents


# ==================================================
# GENERATE RESPONSE
# ==================================================

def generate_response(prompt):
    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    ).to(model.device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=250,
        temperature=0.3,
        do_sample=True
    )

    response = tokenizer.decode(
    outputs[0][inputs.input_ids.shape[1]:],
    skip_special_tokens=True
    )

    return response


# ==================================================
# MAIN RAG FUNCTION
# ==================================================

def answer_query(query):
    context, documents = retrieve_context(query)

    prompt = f"""
You are a medical report assistant.

Use ONLY the information provided in the context.

If the answer is not present, respond with:

Information not found in report.

Context:
{context}

Question:
{query}

Answer:
"""

    answer = generate_response(prompt)

    return answer, documents


# ==================================================
# REPORT SUMMARY
# ==================================================

def summarize_report(report_text):
    prompt = f"""
You are a medical expert.

Generate a patient-friendly summary.

Explain:

1. Important findings
2. High values
3. Low values
4. Possible meaning
5. General lifestyle advice

Report:
{report_text}

Summary:
"""

    return generate_response(prompt)


# ==================================================
# TEST
# ==================================================

if __name__ == "__main__":

    question = "What is the LDL value?"

    answer, docs = answer_query(
        question
    )

    print("\n")
    print("=" * 80)
    print("QUESTION")
    print("=" * 80)
    print(question)

    print("\n")
    print("=" * 80)
    print("ANSWER")
    print("=" * 80)
    print(answer)

    print("\n")
    print("=" * 80)
    print("RETRIEVED DOCUMENTS")
    print("=" * 80)

    for i, doc in enumerate(docs):
        print(f"\nDocument {i + 1}")
        print("-" * 40)
        print(doc[:500])