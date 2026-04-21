from fastapi import FastAPI, Form, Query, UploadFile, File
from pydantic import BaseModel
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader
from langchain_text_splitters  import RecursiveCharacterTextSplitter
from starlette.middleware.sessions import SessionMiddleware
from fastapi import Request
import uuid
import os

from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from client.rq_client import queue
from queues.worker import process_query
from rq.job import Job



from fastapi.middleware.cors import CORSMiddleware
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=[""], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(
    SessionMiddleware,
    secret_key="prakhar-secret",
    same_site="lax",   # 🔥 important
    https_only=False    # for localhost
)
class ChatRequest(BaseModel):
    query: str

# ------------------ STATIC ------------------
static_dir = os.path.join(os.path.dirname(__file__), "static")
if os.path.exists(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")


@app.get('/')
def root():
    return FileResponse(os.path.join(static_dir, "index.html"))

def get_user_id(request: Request):
    if "user_id" not in request.session:
        request.session["user_id"] = str(uuid.uuid4())
    return request.session["user_id"]

@app.get("/debug-session")
def debug(request: Request):
    return {
        "session": dict(request.session)
    }

# ------------------ UPLOAD -----------------
@app.post("/upload")
async def upload_file(request: Request, file: UploadFile = File(...)):
    
    user_id = get_user_id(request)

    upload_dir = f"uploads/{user_id}"
    os.makedirs(upload_dir, exist_ok=True)

    filename = f"{uuid.uuid4()}_{file.filename}"
    file_path = os.path.join(upload_dir, filename)

    with open(file_path, "wb") as f:
        f.write(await file.read())

    docs = load_file(file_path)
    chunks = split_docs(docs, user_id)
    store_embeddings(chunks)

    return {"status": "processed", "chunks": len(chunks)}


# ------------------ LOADERS ------------------
def load_file(file_path):
    if file_path.endswith(".pdf"):
        return PyPDFLoader(file_path).load()
    elif file_path.endswith(".docx"):
        return Docx2txtLoader(file_path).load()
    else:
        raise ValueError("Unsupported file type")


# ------------------ SPLIT ------------------
def split_docs(documents, user_id):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = splitter.split_documents(documents)

    for chunk in chunks:
        chunk.metadata["user_id"] = user_id

    return chunks


# ------------------ VECTOR STORE ------------------
def store_embeddings(chunks):
    from queues.worker import vector_db   # ✅ import here to avoid circular issues
    vector_db.add_documents(chunks)


# ------------------ CHAT ------------------
@app.post('/chat')
def chat(request: Request, body: ChatRequest):
    
    user_id = get_user_id(request)

    payload = {
        "query": body.query,
        "user_id": user_id
    }

    job = queue.enqueue(process_query, payload)

    return {"status": "queued", "job_id": job.id}

# ------------------ JOB STATUS ------------------
@app.get('/job-status')
def get_results(job_id: str = Query(...)):
    job = Job.fetch(job_id, connection=queue.connection)

    return {
        "status": job.get_status(),
        "result": job.result
    }