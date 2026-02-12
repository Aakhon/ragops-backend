from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
from .rag import retrieve, add_docs
from .llama_client import ask_llama
from docx import Document
app = FastAPI()

class Question(BaseModel):
    q: str

@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    filename = file.filename.lower()

    raw = await file.read()

    if filename.endswith(".txt"):
        try:
            content = raw.decode("utf-8")
        except UnicodeDecodeError:
            content = raw.decode("latin-1")

    elif filename.endswith(".docx"):
        from io import BytesIO
        doc = Document(BytesIO(raw))
        content = "\n".join([p.text for p in doc.paragraphs])

    else:
        return {"error": "Unsupported file type. Only .txt and .docx supported."}

    chunks = [c for c in content.split("\n\n") if c.strip()]
    add_docs(chunks)

    return {
        "status": "ingested",
        "filename": file.filename,
        "chunks": len(chunks)
    }

@app.post("/ask")
def ask(q: Question):
    docs = retrieve(q.q)
    context = "\n".join(docs)

    prompt = f"""
You are a precise retrieval assistant.

Answer the question using ONLY the provided context.
Do not create multiple choice options.
Do not add explanations unless asked.
If the answer is not in the context, say: "Not found in provided document."

Context:
{context}

Question:
{q.q}

Answer:
"""
