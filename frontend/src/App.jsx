import { useState, useRef, useEffect } from "react";
import axios from "axios";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  FileUp,
  FileText,
  Send,
  BookOpen,
  Loader2,
  Trash2,
  Sparkles,
  CheckCircle2,
} from "lucide-react";

const API_BASE = import.meta.env.VITE_API_URL || "http://127.0.0.1:8001";

export default function App() {
  const [files, setFiles] = useState([]);
  const [messages, setMessages] = useState([
    {
      role: "assistant",
      content:
        "Welcome to **DocuMind AI**. Bam diker box theke jekono **PDF** upload korun—upload korlei PDF-er clean **Summary** chole ashbe, ar tarpor chat box-e apnar jekono question korte parben.",
      sources: [],
    },
  ]);
  const [input, setInput] = useState("");
  const [uploading, setUploading] = useState(false);
  const [asking, setAsking] = useState(false);
  const [sources, setSources] = useState([]);
  const fileRef = useRef(null);
  const endRef = useRef(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, uploading, asking]);

  const handleUpload = async (file) => {
    if (!file || uploading) return;
    setUploading(true);
    setMessages((prev) => [
      ...prev,
      { role: "user", content: `Uploaded PDF: **${file.name}**` },
    ]);

    const formData = new FormData();
    formData.append("file", file);

    try {
      const res = await axios.post(`${API_BASE}/api/upload`, formData, {
        headers: { "Content-Type": "multipart/form-data" },
      });
      const { filename, total_pages, pages_processed, summary, sources: src } =
        res.data;

      setFiles((prev) => (prev.includes(filename) ? prev : [...prev, filename]));
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: `**Summary of ${filename}** *(${pages_processed} of ${total_pages} pages analyzed)*\n\n${summary}`,
          sources: src || [],
        },
      ]);
      setSources(src || []);
    } catch (err) {
      const msg =
        err.response?.data?.detail ||
        "PDF upload failed. Check if backend is running on port 8001.";
      setMessages((prev) => [
        ...prev,
        { role: "assistant", content: `⚠️ ${msg}`, sources: [] },
      ]);
    } finally {
      setUploading(false);
    }
  };

  const askQuestion = async (e) => {
    e.preventDefault();
    const q = input.trim();
    if (!q || asking || uploading) return;

    setInput("");
    setAsking(true);
    setMessages((prev) => [...prev, { role: "user", content: q }]);

    try {
      const res = await axios.post(`${API_BASE}/api/chat`, { question: q });
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: res.data.answer,
          sources: res.data.sources || [],
        },
      ]);
      setSources(res.data.sources || []);
    } catch (err) {
      const errMsg =
        err.response?.data?.detail ||
        "Answer generate korte somossa hoyeche. Backend terminal check korun.";
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: `⚠️ ${errMsg}`,
          sources: [],
        },
      ]);
    } finally {
      setAsking(false);
    }
  };

  const clearAll = async () => {
    await axios.post(`${API_BASE}/api/reset`).catch(() => {});
    setFiles([]);
    setSources([]);
    setMessages([
      {
        role: "assistant",
        content: "Session cleared. Notun PDF upload korun ba direct question korun!",
        sources: [],
      },
    ]);
  };

  return (
    <div className="min-h-screen bg-[#090d16] text-slate-100 flex flex-col lg:flex-row">
      <input
        type="file"
        accept=".pdf"
        ref={fileRef}
        onChange={(e) => {
          handleUpload(e.target.files?.[0]);
          e.target.value = "";
        }}
        className="hidden"
      />

      {/* Sidebar */}
      <aside className="w-full lg:w-80 bg-[#0d1322] border-b lg:border-b-0 lg:border-r border-slate-800 p-5 flex flex-col justify-between overflow-y-auto lg:h-screen">
        <div>
          <div className="flex items-center gap-2.5 mb-5">
            <div className="p-2 bg-violet-500/15 border border-violet-500/30 rounded-lg">
              <Sparkles className="w-5 h-5 text-violet-400" />
            </div>
            <div>
              <h1 className="text-lg font-bold text-white">DocuMind AI</h1>
              <p className="text-xs text-slate-400">PDF Summarizer & Q&A</p>
            </div>
          </div>

          {/* Drag & Drop Upload Box */}
          <div
            onClick={() => fileRef.current?.click()}
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => {
              e.preventDefault();
              handleUpload(e.dataTransfer.files?.[0]);
            }}
            className="cursor-pointer border-2 border-dashed border-slate-700 hover:border-violet-500 bg-slate-900/60 rounded-2xl p-5 text-center transition mb-5"
          >
            {uploading ? (
              <Loader2 className="w-7 h-7 text-violet-400 mx-auto mb-2 animate-spin" />
            ) : (
              <FileUp className="w-7 h-7 text-violet-400 mx-auto mb-2" />
            )}
            <p className="text-xs font-semibold text-slate-200">
              {uploading ? "Generating PDF Summary..." : "Click or Drag & Drop PDF"}
            </p>
            <p className="text-[11px] text-slate-500 mt-1">
              Instant Summary + Accurate Q&A
            </p>
          </div>

          {/* Uploaded Files */}
          <div className="flex items-center justify-between mb-2">
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">
              Indexed PDFs ({files.length})
            </span>
            {files.length > 0 && (
              <button
                onClick={clearAll}
                className="text-[11px] text-rose-400 hover:text-rose-300 flex items-center gap-1"
              >
                <Trash2 className="w-3 h-3" /> Clear
              </button>
            )}
          </div>

          <div className="space-y-2">
            {files.length === 0 ? (
              <p className="text-xs text-slate-500">No PDFs uploaded yet.</p>
            ) : (
              files.map((f) => (
                <div
                  key={f}
                  className="flex items-center justify-between gap-2 text-xs bg-slate-900 border border-slate-800 px-3 py-2 rounded-lg text-slate-300"
                >
                  <div className="flex items-center gap-2 truncate">
                    <FileText className="w-3.5 h-3.5 text-violet-400 shrink-0" />
                    <span className="truncate">{f}</span>
                  </div>
                  <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
                </div>
              ))
            )}
          </div>
        </div>

        <div className="mt-6 pt-4 border-t border-slate-800 text-[11px] text-slate-500">
          Zero-Hallucination Mode · FastEmbed + Gemini/Groq
        </div>
      </aside>

      {/* Main Chat & Summary Area */}
      <main className="flex-1 flex flex-col h-[85vh] lg:h-screen">
        <div className="flex-1 overflow-y-auto p-4 md:p-6 space-y-5">
          {messages.map((msg, i) => (
            <div
              key={i}
              className={`flex ${
                msg.role === "user" ? "justify-end" : "justify-start"
              }`}
            >
              <div
                className={`max-w-3xl rounded-2xl px-4 py-3.5 text-sm ${
                  msg.role === "user"
                    ? "bg-violet-600 text-white"
                    : "bg-[#111827] border border-slate-800 text-slate-200 w-full"
                }`}
              >
                <div className="markdown-body">
                  <ReactMarkdown remarkPlugins={[remarkGfm]}>
                    {msg.content}
                  </ReactMarkdown>
                </div>

                {msg.sources?.length > 0 && (
                  <div className="mt-3 pt-3 border-t border-slate-800 flex flex-wrap gap-2">
                    {msg.sources.map((s, idx) => (
                      <button
                        key={idx}
                        onClick={() => setSources(msg.sources)}
                        className="text-[11px] px-2.5 py-1 rounded-md bg-slate-800/80 hover:bg-slate-700 border border-slate-700 text-slate-300"
                      >
                        {s.file} · p.{s.page}
                      </button>
                    ))}
                  </div>
                )}
              </div>
            </div>
          ))}

          {(uploading || asking) && (
            <div className="flex items-center gap-2 text-xs text-violet-400 bg-slate-900 border border-slate-800 w-fit px-4 py-3 rounded-xl">
              <Loader2 className="w-4 h-4 animate-spin" />
              {uploading
                ? "Reading PDF & generating summary..."
                : "Verifying facts & generating answer..."}
            </div>
          )}
          <div ref={endRef} />
        </div>

        <form
          onSubmit={askQuestion}
          className="p-4 bg-[#0d1322] border-t border-slate-800"
        >
          <div className="max-w-4xl mx-auto flex gap-2.5">
            <input
              type="text"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder="Ask your question here..."
              className="flex-1 bg-slate-900 border border-slate-700 focus:border-violet-500 focus:outline-none rounded-xl px-4 py-3 text-sm text-white"
            />
            <button
              type="submit"
              disabled={asking || uploading || !input.trim()}
              className="bg-violet-600 hover:bg-violet-500 disabled:opacity-40 text-white font-medium px-5 py-3 rounded-xl flex items-center gap-2 text-sm"
            >
              <Send className="w-4 h-4" />
              Ask
            </button>
          </div>
        </form>
      </main>

      {/* Source Snippets */}
      <aside className="w-full lg:w-80 bg-[#0d1322] border-t lg:border-t-0 lg:border-l border-slate-800 p-5 overflow-y-auto lg:h-screen">
        <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-3 flex items-center gap-1.5">
          <BookOpen className="w-4 h-4 text-violet-400" />
          Source Page Proof
        </h2>
        {sources.length === 0 ? (
          <p className="text-xs text-slate-500">
            PDF upload ba question korle exact kon page theke summary/answer neya hoyeche ta ekhane dekhabe.
          </p>
        ) : (
          <div className="space-y-3">
            {sources.map((s, idx) => (
              <div
                key={idx}
                className="p-3 rounded-xl bg-slate-900 border border-slate-800 space-y-1.5"
              >
                <div className="flex justify-between items-center text-xs">
                  <span className="font-semibold text-violet-400 truncate">
                    {s.file}
                  </span>
                  <span className="px-2 py-0.5 rounded bg-slate-800 text-slate-300 text-[11px]">
                    Page {s.page}
                  </span>
                </div>
                <p className="text-xs text-slate-400 leading-relaxed">
                  “{s.snippet}”
                </p>
              </div>
            ))}
          </div>
        )}
      </aside>
    </div>
  );
}