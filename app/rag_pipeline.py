
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from app.embedding import get_embedding_model
import chromadb

load_dotenv()


def get_relevant_context(question: str):
    # Load embedding model
    embeddings_model = get_embedding_model()

    # Connect to ChromaDB
    client = chromadb.PersistentClient(path="./vector_db")

    collection = client.get_or_create_collection(
        name="customer_support"
    )

    # Convert question into embedding
    question_embedding = embeddings_model.embed_query(question)

    # Search relevant FAQ sections
    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=3
    )

    documents = results.get("documents", [[]])[0]

    return "\n\n".join(documents)


def ask_customer_support(question: str):
    # Retrieve relevant information
    context = get_relevant_context(question)

    # Initialize Google Gemini
    llm = ChatGoogleGenerativeAI(
        model="gemini-3.8-flash",
        temperature=0
    )

    # Create prompt
    prompt = f"""
    You are a helpful customer support agent.

    Answer the customer using only the information provided below.
    If the answer is not available, say:
    "Sorry, I don't have that information. Please contact customer support."

    Knowledge Base:
    {context}

    Customer Question:
    {question}

    Answer:
    """

    # Generate response
    response = llm.invoke(prompt)

    return response.content
