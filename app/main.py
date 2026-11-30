
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from app.rag_pipeline import ask_customer_support
import traceback

app = FastAPI(
    title="Customer Support RAG Agent",
    description="AI-powered customer support using Google Gemini and ChromaDB",
    version="1.0.0"
)


class CustomerQuery(BaseModel):
    question: str


@app.get("/")
def home():
    return {"message": "Customer Support RAG Agent is running!"}


@app.post("/ask")
def ask_question(query: CustomerQuery):
    try:
        answer = ask_customer_support(query.question)

        return {
            "question": query.question,
            "answer": answer
        }

    except Exception as e:
        print("ERROR:", traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))
