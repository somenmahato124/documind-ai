from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pdf_engine import DocuMindEngine

app = FastAPI(title="DocuMind AI API", version="1.3.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = DocuMindEngine()


class ChatRequest(BaseModel):
    question: str


class SourceItem(BaseModel):
    file: str
    page: int
    snippet: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceItem]


class UploadResponse(BaseModel):
    filename: str
    total_pages: int
    pages_processed: int
    summary: str
    sources: list[SourceItem]


@app.get("/")
def root():
    return {"status": "ok", "service": "DocuMind PDF Summarizer & AI Assistant API"}


@app.get("/api/health")
def health():
    return {"status": "healthy", "files": engine.uploaded_files}


@app.post("/api/upload", response_model=UploadResponse)
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
    try:
        content = await file.read()
        return engine.ingest_and_summarize(content, file.filename)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/chat", response_model=ChatResponse)
def chat(payload: ChatRequest):
    q = payload.question.strip()
    if not q:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    try:
        return engine.ask(q)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/reset")
def reset_session():
    engine.reset()
    return {"status": "cleared"}