# api.py
from fastapi import FastAPI, UploadFile, File, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from pathlib import Path
import shutil

from main import build_index, answer_question

app = FastAPI(title="Bedrock RAG PDF Chat")

templates = Jinja2Templates(directory="templates")
app.mount("/static", StaticFiles(directory="static"), name="static")


class ChatRequest(BaseModel):
  question: str


@app.get("/")
def root():
    return {"message": "RAG API is running. Use /docs for Swagger UI."}

@app.post("/ingest-path")
def ingest_path(pdf_path: str):
  build_index(pdf_path)
  return {"status": "ok", "message": f"Indexed {pdf_path}"}


@app.post("/ingest-upload")
async def ingest_upload(file: UploadFile = File(...)):
  if not file.filename.lower().endswith(".pdf"):
    return {"status": "error", "message": "Only PDF files are supported."}

  uploads_dir = Path("uploads")
  uploads_dir.mkdir(exist_ok=True)
  dest_path = uploads_dir / file.filename

  with dest_path.open("wb") as buffer:
    shutil.copyfileobj(file.file, buffer)

  build_index(str(dest_path))
  return {
    "status": "ok",
    "message": f"Uploaded and indexed {file.filename}",
    "pdf_path": str(dest_path),
  }


@app.post("/chat")
def chat_endpoint(req: ChatRequest):
  answer = answer_question(req.question)
  return {"answer": answer}