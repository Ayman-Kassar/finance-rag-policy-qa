# Finance Policy RAG — Document Q&A System

A Retrieval Augmented Generation (RAG) system that answers employee 
questions from internal finance policy documents — with source citations.
Built in two versions: keyword search and vector embeddings.

## 🎯 Business Problem
Finance teams waste hours answering repetitive policy questions:
"What is the hotel limit in New York?"
"Can I book business class?"
"What happens if I submit expenses late?"

This system answers all of them instantly — from your actual documents,
not from AI general knowledge.

## 🔍 Two Versions Built

**Version 1 — Keyword RAG** (`rag_policy.py`)
Splits document into chunks, scores by keyword match, retrieves 
top 3 chunks, sends to Claude with citations.

**Version 2 — Vector RAG** (`rag_vector.py`)
Converts chunks to vector embeddings using ChromaDB.
Finds chunks by meaning not just keywords.
Answers questions even when exact words do not appear in the document.

## 📊 Example
Question: What happens if I submit expenses late?
Answer: Based on Section 5 (Reimbursement Process), expenses submitted
after 30 days risk non-reimbursement. After 60 days, CFO approval
is required for any reimbursement.
## 💡 Why Vector Search Wins
Keyword search fails when question words differ from document words.
Vector search finds "deadline for submitting expenses" even when 
the policy says "must be submitted within 30 days" — same meaning,
different words.

## 🛠️ Tools
- Claude Sonnet API (Anthropic)
- ChromaDB — vector database
- Python 3.12
- python-dotenv

## 🚀 How to Run
```bash
git clone https://github.com/Ayman-Kassar/finance-rag-policy-qa
cd finance-rag-policy-qa
pip install anthropic chromadb python-dotenv
cp .env.example .env  # add your ANTHROPIC_API_KEY

# Run keyword version
python rag_policy.py

# Run vector version  
python rag_vector.py
```

## 🔒 GDPR Note
All processing runs locally. No data sent to external services 
except the Claude API call. No Microsoft account required.
Safe for European finance teams handling sensitive policy documents.

## 💼 Portfolio Context
RAG is the most deployed AI pattern in enterprise finance today.
This demonstrates both implementation versions — from scratch, 
without frameworks, so every step is visible and explainable.
Built by a 15+ year finance professional for real finance use cases.
