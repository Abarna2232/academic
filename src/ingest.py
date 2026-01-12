import os
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# Load your notes
with open(r"C:\Users\ABARNA SANKAR\OneDrive\Desktop\Notes\notes.txt", "r", encoding="utf-8") as f:
    text = f.read()

# Chunk your notes
chunk_size = 500
chunk_overlap = 50
chunks = []
start = 0
while start < len(text):
    end = min(start + chunk_size, len(text))
    chunks.append(text[start:end])
    start += chunk_size - chunk_overlap

print("Split into", len(chunks) ,"chunks")

# Load a local/fine-tuned embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')  # lightweight, fast

# Generate embeddings for all chunks
embeddings = model.encode(chunks, convert_to_numpy=True, show_progress_bar=True)

# Create FAISS index
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

# Save FAISS index
faiss.write_index(index, "faiss_index.index")
print("FAISS index created successfully")
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# Load the FAISS index
index = faiss.read_index("faiss_index.index")

# Load the same embedding model you used
model = SentenceTransformer('all-MiniLM-L6-v2')

# Your original chunks (you need them to map back results)
with open(r"C:\Notes\notes.txt", "r", encoding="utf-8") as f:
    text = f.read()

# Recreate chunks (must match ingestion chunking)
chunk_size = 500
chunk_overlap = 50
chunks = []
start = 0
while start < len(text):
    end = min(start + chunk_size, len(text))
    chunks.append(text[start:end])
    start += chunk_size - chunk_overlap
def query_notes(question, top_k=3):
    # Generate embedding for your question
    q_emb = model.encode([question], convert_to_numpy=True)
    
    # Search in FAISS
    D, I = index.search(q_emb, top_k)  # I = indices of top matches
    
    # Return the relevant chunks
    return [chunks[i] for i in I[0]]

# Example usage
question = "Explain semantic search"
results = query_notes(question)

for i, res in enumerate(results, 1):
    print(f"Result {i}:\n{res}\n---")
import pickle
import faiss

# Save FAISS index
faiss.write_index(index, "faiss_index.index")

# Save chunks for reference
with open("chunks.pkl", "wb") as f:
    pickle.dump(chunks, f)
import pickle
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# Load FAISS index
index = faiss.read_index("faiss_index.index")

# Load chunks
with open("chunks.pkl", "rb") as f:
    chunks = pickle.load(f)

# Load model for embeddings
model = SentenceTransformer("all-MiniLM-L6-v2")
query = input("Ask a question: ")
query_embedding = model.encode(query, convert_to_numpy=True).astype("float32")

# Search top 3 chunks
k = 3
distances, indices = index.search(np.array([query_embedding]), k)

print("\nTop results:")
for i, idx in enumerate(indices[0]):
    print(f"Result {i+1}:\n{chunks[idx]}\n---")
