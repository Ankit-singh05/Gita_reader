from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from llama_cpp import Llama
import numpy as np

# ------------------------------------------------
# 1. Load Text File
# ------------------------------------------------
with open("Bhagavad Gita.txt", "r", encoding="utf-8", errors="ignore") as f:
    text = f.read()

# Split into paragraphs (chunks)
chunks = [p.strip() for p in text.split("\n\n") if p.strip()]

# ------------------------------------------------
# 2. Load Embedding Model (SBERT)
# ------------------------------------------------
embed_model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = embed_model.encode(chunks)

# ------------------------------------------------
# 3. Load LOCAL LLM (Llama)
# ------------------------------------------------
llm = Llama(
    model_path="Llama-3.2-3B-Instruct-Q4_0.gguf",
    n_ctx=4096,     # large context window
    n_threads=6      # depends on CPU
)

# ------------------------------------------------
# 4. Semantic Search Function
# ------------------------------------------------
def search_context(query, top_k=2):
    query_vec = embed_model.encode([query])
    scores = cosine_similarity(query_vec, embeddings).flatten()
    indices = scores.argsort()[::-1][:top_k]
    return [(chunks[i], scores[i]) for i in indices]


# ------------------------------------------------
# 5. Generate Final Answer Using Local LLM
# ------------------------------------------------
def generate_answer(question, context):
    prompt = f"""
You are a helpful spiritual assistant. 
Use the CONTEXT from Bhagavad Gita to answer the QUESTION clearly.

CONTEXT:
{context}

QUESTION:
{question}

Answer in a clear and simple way:
"""

    output = llm(prompt, max_tokens=300, temperature=0.7)
    return output["choices"][0]["text"].strip()


# ------------------------------------------------
# 6. Main Loop
# ------------------------------------------------
print("🔱 Bhagavad Gita Local RAG System (ChatGPT Offline)")
print("Ask anything. Type 'exit' to stop.\n")

while True:
    question = input("❓ Your Question: ")

    if question.lower() in ["exit", "quit", "stop"]:
        break

    print("\n🔍 Finding best matching knowledge...\n")
    context_chunks = search_context(question, top_k=2)

    combined_context = "\n\n".join([c[0] for c in context_chunks])

    print("🤖 Generating answer using local Llama...\n")
    answer = generate_answer(question, combined_context)

    print("📜 FINAL ANSWER:\n")
    print(answer)
    print("\n" + "-"*70 + "\n")
