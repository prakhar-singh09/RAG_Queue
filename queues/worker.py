from dotenv import load_dotenv
import os
import requests

from langchain_huggingface import HuggingFaceEndpointEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient, models

# ------------------ INIT ------------------
load_dotenv()

MODEL_API_KEY = os.getenv("MODEL_API_KEY")
MODEL_URL = os.getenv("MODEL_URL")
MODEL_NAME = os.getenv("MODEL_NAME")

client = QdrantClient(url="http://localhost:6333", verify=False)

embeddings = HuggingFaceEndpointEmbeddings(
    model="BAAI/bge-base-en-v1.5",
    huggingfacehub_api_token=os.getenv("HUGGING_FACE_API_KEY"),
)



# Create collection if it doesn't exist
if not client.collection_exists("rag-collection"):
    client.create_collection(
        collection_name="rag-collection",
        vectors_config={
            "rag-collection-dense": models.VectorParams(
                size=768,           # BAAI/bge-base-en-v1.5 outputs 768 dims
                distance=models.Distance.COSINE,
            )
        },
        sparse_vectors_config={
            "rag-collection-sparse": models.SparseVectorParams(
                index=models.SparseIndexParams(on_disk=False)
            )
        }
    )


vector_db = QdrantVectorStore(
    client=client,
    collection_name="rag-collection",
    embedding=embeddings,
    vector_name="rag-collection-dense",
    sparse_vector_name="rag-collection-sparse"
)

# ------------------ LLM CALL ------------------
def call_llm(messages):
    headers = {
        "Authorization": f"Bearer {MODEL_API_KEY}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "max_tokens": 500,
        "temperature": 0.3,
        "top_p": 1,
        "stream": False
    }

    response = requests.post(
        MODEL_URL,
        headers=headers,
        json=payload,
        timeout=30
    )

    response.raise_for_status()
    return response.json()


# ------------------ HELPER ------------------
def build_context(results):
    context_parts = []

    for r in results:
        page = r.metadata.get("page") or r.metadata.get("page_label")

        if page is not None:
            context_parts.append(f"[Page {page}] {r.page_content}")
        else:
            context_parts.append(r.page_content)

    return "\n\n".join(context_parts)


# ------------------ SUMMARIZATION ------------------
def summarize_document(user_id):
    print("Running summarization...")

    my_filter = models.Filter(
        must=[
            models.FieldCondition(
                key="metadata.user_id",
                match=models.MatchValue(value=str(user_id)),
            )
        ]
    )

    # 🔥 Fetch more chunks for summarization
    results = vector_db.similarity_search(
        query="document",
        k=20,
        filter=my_filter
    )

    if not results:
        return "No document found to summarize."

    # -------- MAP STEP --------
    summaries = []
    for r in results:
        msg = [
            {"role": "system", "content": "Summarize this text briefly."},
            {"role": "user", "content": r.page_content}
        ]

        res = call_llm(msg)
        summaries.append(res["choices"][0]["message"]["content"])

    # -------- REDUCE STEP --------
    final_msg = [
        {"role": "system", "content": "Combine these into a final summary."},
        {"role": "user", "content": "\n\n".join(summaries)}
    ]

    final_res = call_llm(final_msg)
    return final_res["choices"][0]["message"]["content"]


# ------------------ MAIN WORKER ------------------
def process_query(data: dict):
    query = data.get("query")
    user_id = data.get("user_id")

    print("Query:", query)
    print("User ID:", user_id)
    print("-" * 50)

    # 🔥 STEP 1: Detect summarization intent
    if "summarize" in query.lower() or "summary" in query.lower():
        return summarize_document(user_id)

    # 🔥 STEP 2: Normal RAG (Q&A)
    my_filter = models.Filter(
        must=[
            models.FieldCondition(
                key="metadata.user_id",
                match=models.MatchValue(value=str(user_id)),
            )
        ]
    )

    search_results = vector_db.similarity_search(
        query=query,
        k=3,
        filter=my_filter
    )

    print(f"Number of results: {len(search_results)}")

    if not search_results:
        return "I don't know."

    context = build_context(search_results)

    SYSTEM_PROMPT = """
    You are an AI assistant that helps people find information.
    Use ONLY the given context to answer the question.
    Entertain the user.
    Context:
    {context}
    """

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT.format(context=context)},
        {"role": "user", "content": query}
    ]

    response = call_llm(messages)
    answer = response["choices"][0]["message"]["content"]

    return answer