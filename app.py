import os
import logging
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import mcp
import ingest
import rag
from models import LoadModelRequest, UploadResponse, QueryRequest, QueryResponse

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("legal-ai-demo")

app = FastAPI(title="Generative AI for Demystifying Legal Documents")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Or specify your frontend URL, e.g., ["https://your-frontend.vercel.app"]
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
async def on_startup():
    port = os.getenv("PORT", "8000")
    host = os.getenv("HOST", "0.0.0.0")
    device = getattr(mcp, "DEVICE", "cpu")
    logger.info(f"Startup: http://{host}:{port} DEVICE={device}")

@app.get("/health")
async def health():
    device = getattr(mcp, "DEVICE", "cpu")
    return {"status": "ok", "device": device}

@app.post("/load-model")
async def load_model(payload: LoadModelRequest):
    try:
        mcp.load_hf_model(payload.domain)
        return {"message": f"Model loaded for {payload.domain}"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/upload", response_model=UploadResponse)
async def upload(file: UploadFile = File(...), domain: str = Form("general")):
    try:
        content = await file.read()
        doc_id, cnt = ingest.ingest_file(content, file.filename, domain)
        return {"doc_id": doc_id, "message": f"Upload successful for {domain}, chunks={cnt}"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/query", response_model=QueryResponse)
async def query(payload: QueryRequest):
    try:
        answer = rag.answer_query(payload.domain or "general", payload.question, payload.doc_id)
        return JSONResponse(content=answer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)