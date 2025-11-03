# app.py
import os
import streamlit as st
import pdfplumber
import nltk
from nltk.tokenize import sent_tokenize
from typing import List, Tuple
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
import time

nltk.download("punkt", quiet=True)

# Try to import Gemini libs (support both variants)
_GEMINI_CLIENT = None
_GEMINI_STYLE = None
try:
    # older library (common): google.generativeai
    import google.generativeai as genai_old  # type: ignore
    genai_old.configure(api_key=os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
    _GEMINI_CLIENT = genai_old
    _GEMINI_STYLE = "generativeai"
except Exception:
    try:
        # newer library: google-genai (as 'genai' client)
        from google import genai as genai_new  # type: ignore
        # genai_new.Client() uses GOOGLE_API_KEY or service account env; we will init later
        _GEMINI_CLIENT = genai_new
        _GEMINI_STYLE = "google-genai"
    except Exception:
        _GEMINI_CLIENT = None
        _GEMINI_STYLE = None

# ---------------------------
# Config
# ---------------------------
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
EMBED_DIM = 384
GEMINI_MODEL = "gemini-2.5-flash-lite"
DEFAULT_TOP_K = 4

st.set_page_config(page_title="Unified PDF Q/A — Multiple Chunking Strategies", layout="wide")
st.title("Unified PDF Q/A — compare chunking strategies (Gemini)")

# ---------------------------
# Utilities
# ---------------------------
@st.cache_data
def load_embed_model():
    return SentenceTransformer(EMBED_MODEL_NAME)

def extract_text_from_pdf(file) -> str:
    text_pages = []
    with pdfplumber.open(file) as pdf:
        for p in pdf.pages:
            txt = p.extract_text()
            if txt:
                text_pages.append(txt)
    return "\n\n".join(text_pages)

# ---------------------------
# Chunking implementations
# ---------------------------
def sentence_chunking(text: str, sentences_per_chunk: int = 5) -> List[str]:
    sentences = sent_tokenize(text)
    chunks = [" ".join(sentences[i:i+sentences_per_chunk]) for i in range(0, len(sentences), sentences_per_chunk)]
    return [c.strip() for c in chunks if c.strip()]

def paragraph_chunking(text: str, min_par_len: int = 80) -> List[str]:
    pars = [p.strip() for p in text.split("\n\n") if p.strip()]
    merged = []
    buffer = ""
    for p in pars:
        if len(p) < min_par_len:
            buffer = (buffer + " " + p).strip()
        else:
            if buffer:
                merged.append((buffer + " " + p).strip())
                buffer = ""
            else:
                merged.append(p)
    if buffer:
        merged.append(buffer)
    return merged

def fixed_chunking(text: str, chars_per_chunk: int = 1000) -> List[str]:
    text_clean = text.replace("\n", " ")
    chunks = [text_clean[i:i+chars_per_chunk].strip() for i in range(0, len(text_clean), chars_per_chunk)]
    return [c for c in chunks if c]

def overlapping_chunking(text: str, chars_per_chunk: int = 1000, overlap: int = 200) -> List[str]:
    text_clean = text.replace("\n", " ")
    chunks = []
    i = 0
    step = chars_per_chunk - overlap
    while i < len(text_clean):
        chunks.append(text_clean[i:i+chars_per_chunk].strip())
        i += step
    return [c for c in chunks if c]

def recursive_chunking(text: str, max_chars: int = 1000, min_chars: int = 200) -> List[str]:
    pars = [p.strip() for p in text.split("\n\n") if p.strip()]
    out = []
    for p in pars:
        if len(p) <= max_chars:
            out.append(p)
        else:
            sents = sent_tokenize(p)
            chunk = ""
            for s in sents:
                if len(chunk) + len(s) + 1 <= max_chars:
                    chunk = (chunk + " " + s).strip()
                else:
                    if len(chunk) >= min_chars:
                        out.append(chunk)
                        chunk = s
                    else:
                        # brute force split long sentence
                        while len(s) > max_chars:
                            out.append(s[:max_chars])
                            s = s[max_chars:]
                        chunk = s
            if chunk:
                out.append(chunk)
    return [c for c in out if c.strip()]

# Agentic chunking — inspired by Samplechatbot2 (approximation)
def agentic_chunking(text: str, model_embed, top_k:int = 6) -> List[str]:
    """
    Agentic approach (approximate):
    1) Create sentence/paragraph-style chunks
    2) Embed and retrieve top_k by embedding similarity
    3) Ask Gemini to pick the best chunk(s) (a short reasoning step), then return those chunks.
    NOTE: If you prefer the exact Samplechatbot2 agent code, paste it and I'll slot it in.
    """
    # create candidate chunks (paragraph split with fallback to sentences)
    candidates = paragraph_chunking(text, min_par_len=120)
    if len(candidates) < 6:
        candidates = sentence_chunking(text, sentences_per_chunk=4)
    if not candidates:
        candidates = fixed_chunking(text, chars_per_chunk=800)

    # build index quickly
    index, embeds = build_faiss_index(candidates, model_embed)
    # return the top_k candidates as "candidate pool" (we will let Gemini pick)
    # note: we return them; selection happens downstream when answering
    return candidates

# ---------------------------
# Embeddings + FAISS
# ---------------------------
def build_faiss_index(text_chunks: List[str], model) -> Tuple[faiss.IndexFlatIP, np.ndarray]:
    embeds = model.encode(text_chunks, convert_to_numpy=True, show_progress_bar=False)
    faiss.normalize_L2(embeds)
    index = faiss.IndexFlatIP(EMBED_DIM)
    index.add(embeds)
    return index, embeds

def retrieve_top_k_by_index(query: str, model, index: faiss.IndexFlatIP, chunks: List[str], k: int = DEFAULT_TOP_K):
    q_emb = model.encode([query], convert_to_numpy=True)
    faiss.normalize_L2(q_emb)
    D, I = index.search(q_emb, k)
    hits = []
    for idx in I[0]:
        if idx < len(chunks):
            hits.append(chunks[idx])
    # dedupe
    return [h for i,h in enumerate(hits) if h not in hits[:i]]

# ---------------------------
# Gemini calling helpers
# ---------------------------
def call_gemini(prompt: str, max_output_tokens: int = 512) -> str:
    """
    Try to call Gemini using available client. Supports either:
    - google.generativeai (older) with genai.generate(...)
    - google.genai (newer) with client.models.generate_content(...)
    Returns text or error message.
    """
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or os.environ.get("GOOGLE_API_KEY_ALT")
    if not _GEMINI_CLIENT:
        return "Gemini client library not installed. Install google-generativeai or google-genai and set GEMINI_API_KEY env var."

    try:
        # Older style
        if _GEMINI_STYLE == "generativeai":
            gen = _GEMINI_CLIENT
            # many older examples use genai.generate() or genai.create. Try common forms:
            try:
                # attempt typical generate call
                resp = gen.generate(model=GEMINI_MODEL, prompt=prompt, max_output_tokens=max_output_tokens)
                # response may have .text or .output_text
                text = getattr(resp, "text", None) or getattr(resp, "output_text", None)
                if not text:
                    # try dict-like
                    text = getattr(resp, "result", None) or str(resp)
                return text if text else str(resp)
            except Exception:
                # fallback to client.models.generate_content if present
                try:
                    resp = gen.models.generate_content(model=GEMINI_MODEL, contents=prompt)
                    text = getattr(resp, "text", None) or getattr(resp, "content", None) or str(resp)
                    return text
                except Exception as e:
                    return f"Gemini call (generativeai) failed: {e}"
        else:
            # newer google-genai style (from google import genai)
            client_module = _GEMINI_CLIENT
            try:
                client = client_module.Client()
                resp = client.models.generate_content(model=GEMINI_MODEL, contents=prompt, max_output_tokens=max_output_tokens)
                # resp often has .text
                text = getattr(resp, "text", None)
                if text:
                    return text
                # or resp may have a nested structure
                try:
                    # some variants: resp.output[0].content[0].text
                    return str(resp)
                except Exception:
                    return str(resp)
            except Exception as e:
                return f"Gemini call (google-genai) failed: {e}"
    except Exception as e:
        return f"Gemini call error: {e}"

def build_prompt_from_context(question: str, contexts: List[str]) -> str:
    ctx = "\n\n---\n\n".join(contexts)
    prompt = f"""You are an assistant that answers questions from the context extracted from a PDF. Use only the provided context. If the answer is not in context, reply: "I don't know from the document."

Context:
{ctx}

Question:
{question}

Answer succinctly."""
    return prompt

def gemini_select_best_chunk(question: str, candidate_chunks: List[str], max_candidates: int = 6) -> List[str]:
    """
    Ask Gemini to pick the most relevant chunk(s) from a short list.
    We'll pass numbered candidates and ask Gemini to return numbers of 1..N indexes that are most relevant.
    """
    # limit candidates to a reasonable number
    sample = candidate_chunks[:max_candidates]
    numbered = "\n".join([f"{i+1}. {sample[i][:800].replace('\\n',' ')}" for i in range(len(sample))])
    sel_prompt = f"""You are an assistant whose job is to pick the most relevant chunks for answering a user question.
Return a JSON array of integers representing the 1-based indices of the chunks you want to use (best first).
Do NOT write anything else.

Question:
{question}

Candidate chunks:
{numbered}

Now return only a JSON array like: [1, 3]"""
    resp = call_gemini(sel_prompt, max_output_tokens=200)
    # try to parse JSON ints from the response
    import re, json
    try:
        # find first JSON array in text
        m = re.search(r"(\[.*?\])", resp, flags=re.S)
        if m:
            arr = json.loads(m.group(1))
            chosen = []
            for idx in arr:
                if isinstance(idx, int) and 1 <= idx <= len(sample):
                    chosen.append(sample[idx-1])
            return chosen
    except Exception:
        pass
    # fallback: return top-1 candidate
    return [sample[0]] if sample else []

# ---------------------------
# UI
# ---------------------------
col1, col2 = st.columns([1, 2])
with col1:
    st.header("Upload + Question")
    uploaded_file = st.file_uploader("Upload a PDF (one)", type=["pdf"])
    question = st.text_input("Enter a single question (applies to all strategies)")
    st.write("Gemini API key detection:")
    key_present = bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
    st.write("GEMINI_API_KEY or GOOGLE_API_KEY present:", key_present)
    st.markdown("---")
    st.write("Run per-strategy:")
    btn_sentence = st.button("Sentence chunking")
    btn_paragraph = st.button("Paragraph chunking")
    btn_fixed = st.button("Fixed chunking")
    btn_overlapping = st.button("Overlapping chunking")
    btn_recursive = st.button("Recursive chunking")
    btn_agentic = st.button("Agentic chunking (Samplechatbot2 style)")
    btn_gemini_plain = st.button("Gemini Q/A (no chunks)")
    st.markdown("---")
    run_all = st.button("Run ALL strategies (one click)")

with col2:
    st.header("Results")
    exp_sentence = st.expander("Sentence chunking result", expanded=False)
    exp_paragraph = st.expander("Paragraph chunking result", expanded=False)
    exp_fixed = st.expander("Fixed chunking result", expanded=False)
    exp_overlapping = st.expander("Overlapping chunking result", expanded=False)
    exp_recursive = st.expander("Recursive chunking result", expanded=False)
    exp_agentic = st.expander("Agentic chunking result", expanded=False)
    exp_gemini_plain = st.expander("Gemini (no chunk) result", expanded=False)

# load embed model once
embed_model = load_embed_model()

raw_text = ""
if uploaded_file:
    raw_text = extract_text_from_pdf(uploaded_file)
    if not raw_text.strip():
        st.warning("No text extracted from PDF. Consider OCR or try another PDF.")
    else:
        st.success("PDF uploaded and text extracted.")
else:
    if any([btn_sentence, btn_paragraph, btn_fixed, btn_overlapping, btn_recursive, btn_agentic, btn_gemini_plain, run_all]):
        st.warning("Please upload a PDF first.")

def run_chunk_strategy_and_answer(chunks_fn, expander_obj, label:str):
    if not uploaded_file:
        return
    if not question:
        return
    with expander_obj:
        st.info(f"Running {label}...")
        chunks = chunks_fn(raw_text)
        st.write(f"Chunks created: {len(chunks)}")
        with st.expander("Show first 5 chunks"):
            for i,c in enumerate(chunks[:5],1):
                st.write(f"Chunk {i}: {c[:500]}{'...' if len(c)>500 else ''}")

        if not chunks:
            st.error("No chunks produced.")
            return
        idx, embeds = build_faiss_index(chunks, embed_model)
        contexts = retrieve_top_k_by_index(question, embed_model, idx, chunks, k=DEFAULT_TOP_K)
        st.write("Retrieved contexts (top):")
        for i,c in enumerate(contexts,1):
            st.write(f"Context {i}: {c[:400]}{'...' if len(c)>400 else ''}")

        prompt = build_prompt_from_context(question, contexts)
        st.info("Calling Gemini to answer using retrieved contexts...")
        answer = call_gemini(prompt)
        st.markdown("**Answer:**")
        st.write(answer)

# wrappers for button-run
if btn_sentence:
    run_chunk_strategy_and_answer(sentence_chunking, exp_sentence, "Sentence chunking")

if btn_paragraph:
    run_chunk_strategy_and_answer(paragraph_chunking, exp_paragraph, "Paragraph chunking")

if btn_fixed:
    run_chunk_strategy_and_answer(fixed_chunking, exp_fixed, "Fixed chunking")

if btn_overlapping:
    run_chunk_strategy_and_answer(overlapping_chunking, exp_overlapping, "Overlapping chunking")

if btn_recursive:
    run_chunk_strategy_and_answer(recursive_chunking, exp_recursive, "Recursive chunking")

# Agentic chunk flow
if btn_agentic:
    if not uploaded_file:
        st.warning("Upload a PDF first.")
    elif not question:
        st.warning("Enter a question first.")
    else:
        with exp_agentic:
            st.info("Agentic chunking: generating candidate chunks...")
            candidates = agentic_chunking(raw_text, embed_model, top_k=12)
            st.write(f"Candidate pool size: {len(candidates)}")
            with st.expander("Show first candidates"):
                for i,c in enumerate(candidates[:6],1):
                    st.write(f"{i}. {c[:400]}{'...' if len(c)>400 else ''}")

            st.info("Asking Gemini to select best candidate(s)...")
            chosen = gemini_select_best_chunk(question, candidates, max_candidates=8)
            st.write(f"Gemini selected {len(chosen)} chunk(s).")
            for i,c in enumerate(chosen,1):
                st.write(f"Chosen {i}: {c[:500]}{'...' if len(c)>500 else ''}")

            st.info("Calling Gemini to answer using only the selected chunk(s)...")
            prompt = build_prompt_from_context(question, chosen)
            answer = call_gemini(prompt)
            st.markdown("**Agentic Answer:**")
            st.write(answer)

# Gemini plain Q/A (no chunking)
if btn_gemini_plain:
    if not uploaded_file:
        st.warning("Upload a PDF first.")
    elif not question:
        st.warning("Enter a question.")
    else:
        with exp_gemini_plain:
            st.info("Sending the entire extracted text (truncated) to Gemini (may be long).")
            snippet = raw_text[:5000]  # avoid super huge prompt; you may want to increase
            prompt = f"""Use the following document content to answer the question. If answer not present, say "I don't know from the document."

Document (truncated):
{snippet}

Question:
{question}

Answer:"""
            answer = call_gemini(prompt)
            st.write(answer)

# Run all strategies
if run_all:
    if not uploaded_file:
        st.warning("Please upload a PDF first.")
    elif not question:
        st.warning("Please enter a question.")
    else:
        st.info("Running all strategies sequentially (may take a little while)...")
        # small pause so UI updates
        # Sentence
        run_chunk_strategy_and_answer(sentence_chunking, exp_sentence, "Sentence chunking")
        run_chunk_strategy_and_answer(paragraph_chunking, exp_paragraph, "Paragraph chunking")
        run_chunk_strategy_and_answer(fixed_chunking, exp_fixed, "Fixed chunking")
        run_chunk_strategy_and_answer(overlapping_chunking, exp_overlapping, "Overlapping chunking")
        run_chunk_strategy_and_answer(recursive_chunking, exp_recursive, "Recursive chunking")
        # agentic
        with exp_agentic:
            st.info("Agentic flow (select + answer)...")
            candidates = agentic_chunking(raw_text, embed_model, top_k=12)
            chosen = gemini_select_best_chunk(question, candidates, max_candidates=8)
            st.write("Gemini chosen chunks:")
            for i,c in enumerate(chosen,1):
                st.write(f"{i}. {c[:300]}{'...' if len(c)>300 else ''}")
            answer = call_gemini(build_prompt_from_context(question, chosen))
            st.markdown("**Agentic Answer:**")
            st.write(answer)
        # gemini plain
        run_btn = True
        with exp_gemini_plain:
            prompt = f"Document (truncated):\n{raw_text[:4000]}\n\nQuestion:\n{question}\nAnswer:"
            answer = call_gemini(prompt)
            st.write(answer)

st.markdown("---")
st.markdown("**Notes**: This app tries to use Gemini (`gemini-2.5-flash-lite`). "
            "Set `GEMINI_API_KEY` or `GOOGLE_API_KEY` environment variable. "
            "If you want exact chunker/agent code from your repos inserted, paste those files or file contents and I'll swap them in.")
