from fastapi import FastAPI, Query
from client.rq_client import queue
from queues.worker import procees_query
from rq.job import Job


app = FastAPI()

@app.get('/')
def root():
    return {"status": 'Server is up and running'}

@app.post('/chat')
def chat(
    query: str = Query(..., description="The chat query of user")
):
    job = queue.enqueue(procees_query,query)
    return {"status":"queued", "job_id": job.id}

@app.get('/job-status')
def get_results(
        job_id: str = Query(..., description="Job ID")
):
    # job = queue.fetch_job(job_id=job_id)
    # result = job.return_value()
    job = Job.fetch(job_id, connection=queue.connection)

    return {
        "status": job.get_status(),
        "result": job.result
        }