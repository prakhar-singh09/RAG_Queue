import valkey
from rq import Queue

queue = Queue(connection=valkey.Valkey(
    host="localhost",
    port=6379
))

