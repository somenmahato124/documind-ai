import io
import json
import os
import re
import urllib.error
import urllib.request
import numpy as np
from dotenv import load_dotenv
from fastembed import TextEmbedding
from groq import Groq
from pypdf import PdfReader
from rank_bm25 import BM25Okapi
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

load_dotenv("../.env")
load_dotenv()

DOCS_CACHE = "./session_docs.json"
VECS_CACHE = "./session_vecs.npy"


def get_active_groq_model() -> str:
    client = Groq()
    available = [m.id for m in client.models.list().data]
    blocked = ("whisper", "guard", "safeguard", "tts", "playai", "embed", "orpheus")
    chat_models = [m for m in available if not any(b in m.lower() for b in blocked)]

    for keyword in ("llama-3.3-70b", "llama-4", "70b", "llama-3.1-8b", "llama"):
        for m in chat_models:
            if keyword in m.lower():
                return m
    return chat_models[0]


def get_active_gemini_model(api_key: str) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}"
    with urllib.request.urlopen(url, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    models = [
        m["name"].replace("models/", "")
        for m in data.get("models", [])
        if "generateContent" in m.get("supportedGenerationMethods", [])
    ]
    blocked = ("embedding", "aqa", "imagen", "veo", "tts", "robotics", "computer-use", "deep-research")
    valid = [m for m in models if "gemini" in m.lower() and not any(b in m.lower() for b in blocked)]

    for kw in ("gemini-2.5-flash", "gemini-3-flash", "flash-latest", "flash", "pro"):
        for m in valid:
            if kw in m.lower() and "lite" not in m.lower() and "preview" not in m.lower():
                return m
    for kw in ("flash", "gemini"):
        for m in valid:
            if kw in m.lower():
                return m
    if valid:
        return valid[0]
    raise RuntimeError("No active Gemini text generation models found for this API key.")


def call_gemini_api(api_key: str, model_id: str, system_text: str, user_text: str) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent?key={api_key}"
    payload = {
        "system_instruction": {"parts": [{"text": system_text}]},
        "contents": [{"role": "user", "parts": [{"text": user_text}]}],
        "generationConfig": {"temperature": 0.0, "maxOutputTokens": 2048},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=35) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["candidates"][0]["content"]["parts"][0]["text"].strip()
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"Gemini HTTP {e.code}: {err_body[:200]}")


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def chunk_text(text: str, chunk_size: int = 1200, overlap: int = 150) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks


class DocuMindEngine:
    def __init__(self):
        print("Initializing DocuMind PDF Summarizer & Q&A Engine...")
        self.embedder = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
        self.docs: list[dict] = []
        self.doc_vectors: np.ndarray | None = None
        self.bm25: BM25Okapi | None = None
        self.uploaded_files: list[str] = []
        self.chat_history: list[tuple[str, str]] = []

        if os.path.exists(DOCS_CACHE) and os.path.exists(VECS_CACHE):
            try:
                with open(DOCS_CACHE, "r", encoding="utf-8") as f:
                    self.docs = json.load(f)
                self.doc_vectors = np.load(VECS_CACHE)
                if self.docs:
                    self.bm25 = BM25Okapi([tokenize(d["text"]) for d in self.docs])
                    self.uploaded_files = list(
                        dict.fromkeys(d["metadata"].get("source", "Document.pdf") for d in self.docs)
                    )
                    print(f"Restored {len(self.docs)} chunks from previous session.")
            except Exception:
                self.docs = []
                self.doc_vectors = None

        self.llm = None
        if os.getenv("GROQ_API_KEY", "").strip():
            try:
                groq_model = get_active_groq_model()
                self.llm = ChatGroq(model=groq_model, temperature=0.0, max_tokens=2048)
            except Exception as e:
                print(f"Groq init skipped: {e}")

        self.gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
        self.gemini_model = None
        if self.gemini_key:
            try:
                self.gemini_model = get_active_gemini_model(self.gemini_key)
                print(f"DocuMind active LLM: Google Gemini ({self.gemini_model})")
            except Exception as e:
                print(f"Gemini model detection failed ({e}), using Groq fallback.")

        if not self.gemini_model and self.llm:
            print(f"DocuMind active LLM: Groq ({self.llm.model_name})")

    def _generate(self, system_prompt: str, user_prompt: str) -> str:
        if self.gemini_key and self.gemini_model:
            try:
                return call_gemini_api(self.gemini_key, self.gemini_model, system_prompt, user_prompt)
            except Exception as gemini_err:
                if self.llm:
                    print(f"Gemini call failed ({gemini_err}), falling back to Groq...")
                else:
                    raise gemini_err

        if self.llm:
            prompt = ChatPromptTemplate.from_messages([
                ("system", "{sys}"),
                ("human", "{usr}"),
            ])
            chain = prompt | self.llm
            res = chain.invoke({"sys": system_prompt, "usr": user_prompt})
            return re.sub(r"<think>.*?</think>", "", res.content, flags=re.DOTALL).strip()

        raise RuntimeError("No valid GEMINI_API_KEY or GROQ_API_KEY configured in .env")

    def _save_cache(self):
        with open(DOCS_CACHE, "w", encoding="utf-8") as f:
            json.dump(self.docs, f, ensure_ascii=False)
        if self.doc_vectors is not None:
            np.save(VECS_CACHE, self.doc_vectors)

    def reset(self):
        self.docs = []
        self.doc_vectors = None
        self.bm25 = None
        self.uploaded_files = []
        self.chat_history = []
        if os.path.exists(DOCS_CACHE):
            os.remove(DOCS_CACHE)
        if os.path.exists(VECS_CACHE):
            os.remove(VECS_CACHE)

    def ingest_and_summarize(self, file_bytes: bytes, filename: str) -> dict:
        reader = PdfReader(io.BytesIO(file_bytes))
        total_pages = len(reader.pages)
        pages_to_process = min(total_pages, 80)

        new_docs = []
        for page_idx in range(pages_to_process):
            page_text = (reader.pages[page_idx].extract_text() or "").strip()
            if not page_text:
                continue
            for piece in chunk_text(page_text):
                if len(piece.strip()) > 30:
                    new_docs.append({
                        "text": piece.strip(),
                        "metadata": {"source": filename, "page": page_idx}
                    })

        if not new_docs:
            raise ValueError("Ei PDF-e kono selectable text pawa jayni (scanned image PDF support kore na).")

        texts = [d["text"] for d in new_docs]
        new_vecs = np.array(list(self.embedder.embed(texts)), dtype=np.float32)
        norms = np.linalg.norm(new_vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        new_vecs = new_vecs / norms

        self.docs.extend(new_docs)
        if self.doc_vectors is None:
            self.doc_vectors = new_vecs
        else:
            self.doc_vectors = np.vstack([self.doc_vectors, new_vecs])

        self._save_cache()
        self.bm25 = BM25Okapi([tokenize(d["text"]) for d in self.docs])
        if filename not in self.uploaded_files:
            self.uploaded_files.append(filename)

        total_chars = sum(len(d["text"]) for d in new_docs)
        if total_chars <= 18000:
            sample_docs = new_docs
        else:
            indices = np.linspace(0, len(new_docs) - 1, 10, dtype=int)
            sample_docs = [new_docs[int(i)] for i in indices]

        context_blocks = []
        sources = []
        seen_pages = set()

        for doc in sample_docs:
            p_num = doc["metadata"]["page"] + 1
            context_blocks.append(f"[Page {p_num}]\n{doc['text']}")
            if p_num not in seen_pages:
                seen_pages.add(p_num)
                sources.append({
                    "file": filename,
                    "page": p_num,
                    "snippet": doc["text"][:220].strip() + "..."
                })

        full_context = "\n\n---\n\n".join(context_blocks)[:18000]

        sys_prompt = """You are DocuMind AI, an accurate document analyst.
Generate ONLY a clean, faithful summary of the uploaded PDF using strictly the facts in the Document Content below.

Rules:
1. Do NOT invent or assume anything outside the text.
2. Do NOT generate Q&A pairs or follow-up questions—provide ONLY the summary.
3. Lead directly with the Overview in sentence 1 (no robotic intro).
4. Cite exact page numbers inline like `(Page 2)`.

Exact Output Format:
### Overview
(2-3 clear sentences capturing the core purpose and main conclusion of the PDF)

### Key Highlights
- **Topic / Point:** Clear, factual summary with exact numbers or key details (Page X)."""

        usr_prompt = f"Document: {filename}\n\nDocument Content:\n{full_context}"
        clean_summary = self._generate(sys_prompt, usr_prompt)

        return {
            "filename": filename,
            "total_pages": total_pages,
            "pages_processed": pages_to_process,
            "summary": clean_summary,
            "sources": sources[:6],
        }

    def ask(self, question: str) -> dict:
        history_str = "\n".join(
            [f"User: {q}\nAssistant: {a}" for q, a in self.chat_history[-4:]]
        ) or "None"

        if not self.docs or self.doc_vectors is None or self.bm25 is None:
            sys_prompt = """You are DocuMind AI, an accurate, crystal-clear AI assistant.
Rules:
1. Give well-structured, accurate answers using **bold** key terms, bullet points, numbered steps, or Markdown tables.
2. Never guess or fabricate facts, dates, or formulas. If something is uncertain, state it clearly.
3. Match the user's language (English, Bengali, or Banglish) naturally."""
            usr_prompt = f"Recent Conversation:\n{history_str}\n\nUser Question: {question}"
            clean_answer = self._generate(sys_prompt, usr_prompt)
            self.chat_history.append((question, clean_answer))
            return {"answer": clean_answer, "sources": []}

        total_chars = sum(len(d["text"]) for d in self.docs)
        if total_chars <= 22000:
            retrieved_docs = self.docs
        else:
            q_vec = next(self.embedder.embed([question])).astype(np.float32)
            q_norm = np.linalg.norm(q_vec)
            if q_norm > 0:
                q_vec = q_vec / q_norm

            sim_scores = self.doc_vectors @ q_vec
            vec_indices = [int(i) for i in np.argsort(sim_scores)[::-1][:25]]

            bm25_scores = self.bm25.get_scores(tokenize(question))
            bm25_indices = [int(i) for i in np.argsort(bm25_scores)[::-1][:25]]

            rrf_scores = {}
            for rank, idx in enumerate(vec_indices):
                rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (60 + rank + 1)
            for rank, idx in enumerate(bm25_indices):
                rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (60 + rank + 1)

            ranked_indices = sorted(rrf_scores.keys(), key=lambda i: rrf_scores[i], reverse=True)[:8]
            retrieved_docs = [self.docs[i] for i in ranked_indices]

        context_blocks = []
        sources = []
        seen_sources = set()

        for doc in retrieved_docs:
            fname = doc["metadata"].get("source", "Document.pdf")
            p_num = doc["metadata"].get("page", 0) + 1
            text = doc["text"]
            context_blocks.append(f"[File: {fname} | Page: {p_num}]\n{text}")

            if (fname, p_num) not in seen_sources:
                seen_sources.add((fname, p_num))
                sources.append({
                    "file": fname,
                    "page": p_num,
                    "snippet": text[:220].strip() + "..."
                })

        full_context = "\n\n---\n\n".join(context_blocks)[:22000]

        sys_prompt = """You are DocuMind AI, an accurate, truthful, and well-structured AI assistant.
You have the user's uploaded PDF excerpts AND general knowledge. Follow these strict rules so you NEVER give a wrong answer:

1. **PDF Questions (Highest Priority):**
   - Base your answer **100% strictly on the facts in the Uploaded PDF Content**.
   - NEVER invent, guess, or alter any number, name, date, definition, or conclusion from the PDF.
   - Cite exact page numbers inline like `(Page 3)`.
   - If the user asks for a specific detail from the PDF that is NOT present in the PDF text, clearly say: `"Uploaded PDF-e ei specific information-ta nei."` Do NOT make up a fake PDF fact.

2. **Out-of-Topic / General Questions:**
   - If the user asks a general knowledge, coding, or conceptual question unrelated to the uploaded PDF, start with a short italic note: `*(Note: Ei topic-ta uploaded PDF-e nei, general knowledge theke answer deya holo)*` and then provide a completely accurate, verified answer.

3. **Presentation & Language:**
   - Start directly with the answer in sentence 1 (no robotic filler).
   - Use **bold** key terms, bullet points, numbered lists, or Markdown tables for maximum clarity.
   - Match the user's language (English, Bengali, or Banglish) naturally."""

        usr_prompt = f"Recent Conversation:\n{history_str}\n\nUploaded PDF Content:\n{full_context}\n\nUser Question: {question}"
        clean_answer = self._generate(sys_prompt, usr_prompt)

        self.chat_history.append((question, clean_answer))

        if "uploaded pdf-e ei" in clean_answer.lower() and "general knowledge" in clean_answer.lower():
            return {"answer": clean_answer, "sources": []}

        return {"answer": clean_answer, "sources": sources[:6]}