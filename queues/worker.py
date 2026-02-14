from dotenv import load_dotenv
import os
from langchain_huggingface import HuggingFaceEndpointEmbeddings
from langchain_qdrant import QdrantVectorStore
import requests


load_dotenv()


MODEL_API_KEY = os.getenv("MODEL_API_KEY")
MODEL_URL = os.getenv("MODEL_URL")
MODEL_NAME = os.getenv("MODEL_NAME")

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


embeddings = HuggingFaceEndpointEmbeddings(
    model="BAAI/bge-base-en-v1.5",
    huggingfacehub_api_token=os.getenv("HUGGING_FACE_API_KEY"),
)


vector_db = QdrantVectorStore.from_existing_collection(
   url = "http://localhost:6333",
   collection_name="rag-collection",
   embedding=embeddings
)


def procees_query(query:str):
        print("Searching chunks", query)
# relevant chunks
        search_results = vector_db.similarity_search(query=query)

        context = "\n\n\n".join([f"Page Content: {result.page_content}\nPage Number: {result.metadata['page_label']}\nFile Location: {result.metadata['source']}" for result in search_results])

        SYSTEM_PROMPT = """
        You are an AI assistant that helps people find information.
        Use the following pieces of context to answer the question at the end and navigate the user to open the right page number in the document.
        Context:
        {context}
        """

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT.format(context=context)},   
            {"role": "user", "content": query}
        ]
        response = call_llm(messages=messages)
        ans = response["choices"][0]["message"]["content"]
        print("Answer: ", ans)
        return ans

