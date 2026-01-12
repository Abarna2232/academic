import os
from openai import OpenAI

# ----------------------
# Step 0: API key
# ----------------------
os.environ["OPENAI_API_KEY"] = "ENTER_YOUR_API"
client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

# ----------------------
# Step 1: Load notes
# ----------------------
try:
    with open("notes.txt", "r", encoding="utf-8") as f:
        text = f.read()
except FileNotFoundError:
    print("Error: 'notes.txt' file not found in the current folder.")
    exit()

# ----------------------
# Step 1a: Split notes into 
# ----------------------
def split_text(text, chunk_size=300, overlap=50):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks

chunks = split_text(text)

# ----------------------
# Step 2: Ask user question
# ----------------------
query = input("Ask your question: ").lower()

# ----------------------
# Step 3: Find relevant chunks (simple keyword search)
# ----------------------
def find_relevant_chunks(query, chunks, top_n=3):
    scores = []
    query_words = query.split()
    for chunk in chunks:
        score = sum(word in chunk.lower() for word in query_words)
        scores.append(score)
    top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_n]
    return [chunks[i] for i in top_indices if scores[i] > 0]

relevant_chunks = find_relevant_chunks(query, chunks, top_n=3)

if not relevant_chunks:
    relevant_chunks = chunks[:2]

context = "\n".join(relevant_chunks)

# ----------------------
# Step 4: Prepare GPT prompt
# ----------------------
prompt = f"""
You are an academic assistant.
Answer ONLY using the context below.
If the answer is not present, say exactly:
"Information not available in the notes."

Context:
{context}

Question:
{query}

Answer with source reference.
"""

# ----------------------
# Step 5: Get answer from GPT safely
# ----------------------
try:
    completion = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )
    answer = completion.choices[0].message.content
except Exception as e:
    print(f"Warning: API call failed ({e})")
    answer = "This is a simulated GPT answer."

# ----------------------
# Step 6: Print answer
# ----------------------
print("\nAnswer:\n", answer)