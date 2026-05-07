import anthropic
import chromadb
from dotenv import load_dotenv
load_dotenv()

client = anthropic.Anthropic()

# STEP 1 — Load document
print("=" * 50)
print("STEP 1: Loading and chunking document...")
print("=" * 50)

with open("finance_policy.txt", "r", encoding="utf-8") as f:
    full_text = f.read()

# Split into chunks
chunks = [chunk.strip() for chunk in full_text.split("\n\n") if chunk.strip()]
print(f"Created {len(chunks)} chunks")

# STEP 2 — Create embeddings using Claude's embedding via Chroma
print("\n" + "=" * 50)
print("STEP 2: Creating vector embeddings...")
print("=" * 50)

# Use Chroma's built-in embedding function
chroma_client = chromadb.Client()

# Create a collection — like a vector database table
collection = chroma_client.create_collection(
    name="finance_policy",
    metadata={"hnsw:space": "cosine"}
)

# Add chunks to the collection — Chroma embeds them automatically
collection.add(
    documents=chunks,
    ids=[f"chunk_{i}" for i in range(len(chunks))]
)

print(f"Added {len(chunks)} chunks to vector database")

# STEP 3 — Query with vector search
print("\n" + "=" * 50)
print("STEP 3: Vector search...")
print("=" * 50)

questions = [
    "Can I book business class to New York and what is the hotel limit?",
    "What happens if I submit expenses late?",
    "Can I use Airbnb for accommodation?",
    "What is the mileage rate for using my own car?"
]

for question in questions:
    print(f"\nQuestion: {question}")
    
    # Vector search — finds semantically similar chunks
    results = collection.query(
        query_texts=[question],
        n_results=2
    )
    
    top_chunks = results["documents"][0]
    context = "\n\n".join(top_chunks)
    
    # STEP 4 — Generate answer
    message = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=400,
        temperature=0,
        system="""You are a helpful HR assistant answering questions about company policy.
Answer based only on the policy excerpts provided.
Be concise — maximum 3 sentences.
Always mention the specific policy section.""",
        messages=[
            {
                "role": "user",
                "content": f"""
<policy_excerpts>
{context}
</policy_excerpts>

<question>{question}</question>

Answer concisely based only on the excerpts above.
"""
            }
        ]
    )
    
    print(f"Answer: {message.content[0].text}")
    print("-" * 40)