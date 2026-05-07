import anthropic
from dotenv import load_dotenv
load_dotenv()

# Simple RAG without external vector database
# We will do this manually so you understand every step

# STEP 1 — LOAD the document
print("=" * 50)
print("STEP 1: Loading document...")
print("=" * 50)

with open("finance_policy.txt", "r") as f:
    full_text = f.read()

print(f"Document loaded: {len(full_text)} characters")

# STEP 2 — CHUNK the document
print("\n" + "=" * 50)
print("STEP 2: Chunking document...")
print("=" * 50)

# Split by double newline to get sections
chunks = [chunk.strip() for chunk in full_text.split("\n\n") if chunk.strip()]

print(f"Created {len(chunks)} chunks:")
for i, chunk in enumerate(chunks):
    print(f"  Chunk {i+1}: {chunk[:60]}...")

# STEP 3 — RETRIEVE relevant chunks
print("\n" + "=" * 50)
print("STEP 3: Retrieving relevant chunks...")
print("=" * 50)

# User question
question = "Can I book business class to New York and what is the hotel limit?"
print(f"Question: {question}")

# Simple keyword search for now
# (Next step we will use proper vector embeddings)
question_words = question.lower().split()

def score_chunk(chunk, question_words):
    chunk_lower = chunk.lower()
    score = sum(1 for word in question_words if word in chunk_lower)
    return score

scored_chunks = [(chunk, score_chunk(chunk, question_words)) for chunk in chunks]
scored_chunks.sort(key=lambda x: x[1], reverse=True)

# Take top 3 most relevant chunks
top_chunks = [chunk for chunk, score in scored_chunks[:3]]

print(f"\nTop 3 relevant chunks found:")
for i, chunk in enumerate(top_chunks):
    print(f"\n  Chunk {i+1}:")
    print(f"  {chunk[:100]}...")

# STEP 4 — GENERATE answer using Claude
print("\n" + "=" * 50)
print("STEP 4: Generating answer with Claude...")
print("=" * 50)

client = anthropic.Anthropic()

context = "\n\n".join(top_chunks)

message = client.messages.create(
    model="claude-sonnet-4-6",
    max_tokens=500,
    temperature=0,
    system="""You are a helpful HR assistant that answers questions about company policies.
Only answer based on the policy excerpts provided.
If the answer is not in the excerpts, say "This is not covered in the policy excerpts provided."
Always cite which section you are referencing.""",
    messages=[
        {
            "role": "user",
            "content": f"""
<policy_excerpts>
{context}
</policy_excerpts>

<question>
{question}
</question>

Answer the question based only on the policy excerpts above.
"""
        }
    ]
)

print(f"\nQuestion: {question}")
print(f"\nAnswer:")
print(message.content[0].text)