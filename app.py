import os
import tempfile
import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

st.set_page_config(page_title="PersonalMind AI", page_icon="🧠", layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
* { font-family: 'Inter', sans-serif; }
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 1rem 2rem !important; }

.hero {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    padding: 24px 32px; border-radius: 16px; margin-bottom: 20px;
    display: flex; align-items: center; gap: 16px;
    box-shadow: 0 8px 32px rgba(102,126,234,0.3);
}
.hero h1 { color: white; font-size: 26px; font-weight: 700; margin: 0; }
.hero p { color: rgba(255,255,255,0.8); font-size: 13px; margin: 4px 0 0 0; }

.stat-badge {
    background: linear-gradient(135deg, #667eea, #764ba2);
    color: white; padding: 5px 12px; border-radius: 20px;
    font-size: 12px; font-weight: 600; display: inline-block; margin: 3px;
}
.user-msg {
    background: linear-gradient(135deg, #667eea, #764ba2);
    color: white; padding: 12px 16px;
    border-radius: 18px 18px 4px 18px;
    margin: 8px 0 8px 15%; font-size: 14px; line-height: 1.6;
}
.ai-msg {
    background: #f8fafc; color: #1e293b;
    padding: 12px 16px; border-radius: 18px 18px 18px 4px;
    margin: 8px 15% 8px 0; font-size: 14px; line-height: 1.6;
    border: 1px solid #e2e8f0;
    box-shadow: 0 2px 8px rgba(0,0,0,0.06);
}
.msg-label { font-size: 11px; font-weight: 600; margin-bottom: 4px; opacity: 0.6; text-transform: uppercase; }
.doc-tag {
    font-size: 10px; background: rgba(102,126,234,0.15);
    color: #667eea; padding: 2px 8px; border-radius: 10px;
    display: inline-block; margin-bottom: 4px;
}
.quiz-card {
    background: white; border: 2px solid #e2e8f0;
    border-radius: 16px; padding: 20px; margin: 10px 0;
    box-shadow: 0 4px 12px rgba(0,0,0,0.06);
}
.quiz-q { font-size: 15px; font-weight: 600; color: #1e293b; margin-bottom: 12px; }
.score-box {
    background: linear-gradient(135deg, #667eea, #764ba2);
    color: white; padding: 20px; border-radius: 16px;
    text-align: center; margin: 16px 0;
}
.source-box {
    background: #f1f5f9; border-left: 3px solid #667eea;
    padding: 8px 12px; border-radius: 6px;
    font-size: 12px; color: #475569; margin: 4px 0;
}
.stButton > button {
    background: linear-gradient(135deg, #667eea, #764ba2) !important;
    color: white !important; border: none !important;
    border-radius: 10px !important; font-weight: 600 !important;
}
.stTabs [data-baseweb="tab"] { font-weight: 600 !important; }
.stTabs [aria-selected="true"] { color: #667eea !important; }
</style>
""", unsafe_allow_html=True)

# ── Session state ─────────────────────────────────────────────
defaults = {
    "chat_history": [],
    "all_chunks": {},
    "doc_stats": {},
    "active_docs": [],
    "quiz_questions": [],
    "quiz_answers": {},
    "quiz_submitted": False,
    "auto_summary": "",
    "summary_docs": [],
}
for key, val in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = val

# ── LLM ───────────────────────────────────────────────────────
def get_llm():
    return ChatGroq(groq_api_key=GROQ_API_KEY, model_name="llama-3.3-70b-versatile",
                    temperature=0.3, max_tokens=2048)

# ── PDF Processing ────────────────────────────────────────────
def process_pdf(uploaded_file):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name
    loader = PyPDFLoader(tmp_path)
    documents = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_documents(documents)
    for chunk in chunks:
        chunk.metadata["source_file"] = uploaded_file.name
    pages = len(documents)
    words = sum(len(d.page_content.split()) for d in documents)
    os.unlink(tmp_path)
    return chunks, pages, words

# ── Retrieval ─────────────────────────────────────────────────
def get_relevant_chunks(chunks, question, k=5):
    stop = {'the','a','an','is','are','was','were','what','how','why','when','where','who',
            'with','for','from','have','has','do','does','will','would','could','should',
            'of','in','on','at','to','and','or','but','if','as','by','this','that',
            'i','me','my','you','your','it','its','we','our'}
    qwords = set(question.lower().split()) - stop
    scored = []
    for chunk in chunks:
        text = chunk.page_content.lower()
        score = sum(2 for w in qwords if w in text)
        if question.lower()[:20] in text:
            score += 3
        scored.append((score, chunk))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [c for _, c in scored[:k]]

def get_active_chunks():
    chunks = []
    for doc in st.session_state.active_docs:
        chunks.extend(st.session_state.all_chunks.get(doc, []))
    return chunks

# ── Conversational answer with memory ────────────────────────
def get_answer(question, chat_history):
    chunks = get_active_chunks()
    if not chunks:
        return "Please select at least one document to chat with.", []

    docs = get_relevant_chunks(chunks, question)
    context = "\n\n".join([
        f"[From: {d.metadata.get('source_file','doc')}]\n{d.page_content}"
        for d in docs
    ])

    history_text = ""
    for m in chat_history[-10:]:
        role = "User" if m["role"] == "user" else "Assistant"
        history_text += f"{role}: {m['content']}\n\n"

    doc_names = ", ".join(st.session_state.active_docs)

    prompt = f"""You are PersonalMind, a smart and conversational AI assistant helping the user understand their documents.
Active documents: {doc_names}

--- DOCUMENT CONTEXT ---
{context}
--- END CONTEXT ---

--- CONVERSATION HISTORY ---
{history_text}--- END HISTORY ---

User: {question}

Be conversational like ChatGPT. Use the conversation history to understand follow-up questions like "tell me more", "explain that", "what about X". Answer based on the documents. If info comes from multiple docs, say which one. Use bullet points only for lists."""

    response = get_llm().invoke(prompt)
    return response.content, docs

# ── Summary ───────────────────────────────────────────────────
def generate_summary(chunks, doc_names):
    context = "\n\n".join([
        f"[{c.metadata.get('source_file','doc')}]: {c.page_content}"
        for c in chunks[:8]
    ])
    prompt = f"""Summarise the following document(s): {', '.join(doc_names)}

Content:
{context}

Format your response as:

**Overview:** [2-3 sentence overview]

**Key Points:**
• [point 1]
• [point 2]
• [point 3]
• [point 4]
• [point 5]

**Main Takeaway:** [1 sentence]"""
    response = get_llm().invoke(prompt)
    return response.content

# ── Quiz ──────────────────────────────────────────────────────
def generate_quiz(chunks, num_q=5):
    context = "\n\n".join([c.page_content for c in chunks[:8]])
    prompt = f"""Generate exactly {num_q} multiple choice questions from this content.

Content:
{context}

Return ONLY this format:
Q1: [question]
A: [correct answer]
B: [wrong answer]
C: [wrong answer]
D: [wrong answer]
ANSWER: A

Repeat for all {num_q} questions. Always put correct answer as A."""
    response = get_llm().invoke(prompt)
    return parse_quiz(response.content)

def parse_quiz(text):
    import re, random
    questions = []
    blocks = re.split(r'\n(?=Q\d+:)', text.strip())
    for block in blocks:
        lines = [l.strip() for l in block.strip().split('\n') if l.strip()]
        q = {"question": "", "options": {}, "answer": "A"}
        for line in lines:
            if re.match(r'Q\d+:', line):
                q["question"] = re.sub(r'Q\d+:\s*', '', line)
            elif line.startswith('A:'):
                q["options"]["A"] = line[2:].strip()
            elif line.startswith('B:'):
                q["options"]["B"] = line[2:].strip()
            elif line.startswith('C:'):
                q["options"]["C"] = line[2:].strip()
            elif line.startswith('D:'):
                q["options"]["D"] = line[2:].strip()
            elif line.startswith('ANSWER:'):
                q["answer"] = line.replace('ANSWER:', '').strip()
        if q["question"] and len(q["options"]) >= 2:
            correct_text = q["options"].get(q["answer"], "")
            opts = list(q["options"].items())
            random.shuffle(opts)
            q["options"] = dict(opts)
            for k, v in q["options"].items():
                if v == correct_text:
                    q["answer"] = k
                    break
            questions.append(q)
    return questions

# ════════════════════════════════════
# UI
# ════════════════════════════════════

st.markdown("""
<div class="hero">
    <div style="font-size:42px">🧠</div>
    <div>
        <h1>PersonalMind</h1>
        <p>Upload multiple PDFs · Chat conversationally · Auto summary · Quiz yourself — powered by Groq & LLaMA 3.3</p>
    </div>
</div>
""", unsafe_allow_html=True)

left, right = st.columns([1, 2.2])

with left:
    st.markdown("#### 📄 Upload PDFs")
    st.markdown('<div style="font-size:11px;color:#94a3b8;margin-bottom:6px">You can upload multiple PDFs at once</div>', unsafe_allow_html=True)
    uploaded_files = st.file_uploader("", type=["pdf"], accept_multiple_files=True, label_visibility="collapsed")

    if uploaded_files:
        for uf in uploaded_files:
            if uf.name not in st.session_state.all_chunks:
                with st.spinner(f"Reading {uf.name[:25]}..."):
                    chunks, pages, words = process_pdf(uf)
                    st.session_state.all_chunks[uf.name] = chunks
                    st.session_state.doc_stats[uf.name] = {"pages": pages, "words": words, "chunks": len(chunks)}
                    if uf.name not in st.session_state.active_docs:
                        st.session_state.active_docs.append(uf.name)
                st.success(f"✅ Loaded!")

    if st.session_state.all_chunks:
        st.markdown("#### 📚 Documents")
        st.markdown('<div style="font-size:11px;color:#94a3b8;margin-bottom:6px">✅ = active for chat | 🗑 = remove</div>', unsafe_allow_html=True)

        for doc_name in list(st.session_state.all_chunks.keys()):
            s = st.session_state.doc_stats.get(doc_name, {})
            is_active = doc_name in st.session_state.active_docs
            col_doc, col_del = st.columns([5, 1])
            with col_doc:
                label = f"{'✅' if is_active else '⬜'} {doc_name[:22]}{'...' if len(doc_name)>22 else ''}"
                if st.button(label, key=f"toggle_{doc_name}", use_container_width=True):
                    if is_active and len(st.session_state.active_docs) > 1:
                        st.session_state.active_docs.remove(doc_name)
                    elif not is_active:
                        st.session_state.active_docs.append(doc_name)
                    st.rerun()
            with col_del:
                if st.button("🗑", key=f"del_{doc_name}"):
                    del st.session_state.all_chunks[doc_name]
                    del st.session_state.doc_stats[doc_name]
                    if doc_name in st.session_state.active_docs:
                        st.session_state.active_docs.remove(doc_name)
                    st.session_state.chat_history = []
                    st.rerun()
            if is_active:
                st.markdown(
                    f'<span class="stat-badge">📖 {s.get("pages",0)}p</span>'
                    f'<span class="stat-badge">📝 {s.get("words",0):,}w</span>',
                    unsafe_allow_html=True)

        if st.session_state.active_docs:
            st.markdown(
                f'<div style="background:#f0f4ff;border:1px solid #c7d2fe;border-radius:10px;'
                f'padding:10px;margin-top:10px;">'
                f'<div style="color:#94a3b8;font-size:11px">CHATTING WITH</div>'
                f'<div style="color:#667eea;font-size:13px;font-weight:600">'
                f'{len(st.session_state.active_docs)} doc(s) active</div></div>',
                unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("#### 💡 Try asking")
    for q in ["Summarise this document", "Compare the two documents",
              "What are the key findings?", "What problem does this solve?"]:
        st.markdown(
            f'<div style="background:#f1f5f9;border:1px solid #e2e8f0;border-radius:8px;'
            f'padding:8px 12px;margin:4px 0;font-size:12px;color:#64748b">💬 {q}</div>',
            unsafe_allow_html=True)

    st.markdown("---")
    c1, c2 = st.columns(2)
    with c1:
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.chat_history = []
            st.session_state.quiz_questions = []
            st.session_state.quiz_answers = {}
            st.session_state.quiz_submitted = False
            st.rerun()
    with c2:
        if st.button("🔄 Reset All", use_container_width=True):
            for k in list(defaults.keys()):
                v = defaults[k]
                st.session_state[k] = v.copy() if isinstance(v, (list, dict)) else v
            st.rerun()

with right:
    if not st.session_state.all_chunks:
        st.markdown("""
        <div style="text-align:center;padding:80px 20px;color:#94a3b8">
            <div style="font-size:56px;margin-bottom:16px">📂</div>
            <h3 style="color:#64748b">Upload one or more PDFs to get started</h3>
            <p style="font-size:13px">✨ Multi-PDF support — upload several docs and chat across all of them<br>
            💬 Conversational memory — ask follow-up questions naturally</p>
        </div>""", unsafe_allow_html=True)
    else:
        tab1, tab2, tab3 = st.tabs(["💬 Chat", "📋 Summary", "🎯 Quiz Me"])

        with tab1:
            if not st.session_state.chat_history:
                active_names = ", ".join([n[:20] for n in st.session_state.active_docs])
                st.markdown(f"""
                <div style="text-align:center;padding:40px 20px;color:#94a3b8">
                    <div style="font-size:36px;margin-bottom:12px">💬</div>
                    <p style="font-size:14px;color:#64748b">
                        Chatting with <b style="color:#667eea">{active_names}</b>
                    </p>
                    <p style="font-size:12px">I remember our full conversation — ask follow-ups naturally!</p>
                </div>""", unsafe_allow_html=True)

            for msg in st.session_state.chat_history:
                if msg["role"] == "user":
                    st.markdown(
                        f'<div class="msg-label" style="text-align:right;color:#667eea">You</div>'
                        f'<div class="user-msg">{msg["content"]}</div>',
                        unsafe_allow_html=True)
                else:
                    if "source_docs" in msg and msg["source_docs"]:
                        src_files = list(set([
                            d.metadata.get("source_file", "")
                            for d in msg["source_docs"]
                            if d.metadata.get("source_file")
                        ]))
                        tags = "".join([f'<span class="doc-tag">📄 {f[:20]}</span> ' for f in src_files])
                        st.markdown(tags, unsafe_allow_html=True)
                    st.markdown(
                        f'<div class="msg-label" style="color:#94a3b8">🧠 PersonalMind</div>'
                        f'<div class="ai-msg">{msg["content"]}</div>',
                        unsafe_allow_html=True)

            if st.session_state.chat_history and st.session_state.chat_history[-1]["role"] == "assistant":
                last = st.session_state.chat_history[-1]
                if "source_docs" in last and last["source_docs"]:
                    with st.expander(f"📚 View {len(last['source_docs'])} source chunks"):
                        for i, src in enumerate(last["source_docs"], 1):
                            pg = src.metadata.get("page", "?")
                            fname = src.metadata.get("source_file", "")
                            preview = src.page_content[:200].replace("\n", " ")
                            pg_num = int(pg)+1 if str(pg).isdigit() else pg
                            st.markdown(
                                f'<div class="source-box"><b>Chunk {i} · {fname[:20]} · Page {pg_num}</b>'
                                f'<br>{preview}...</div>',
                                unsafe_allow_html=True)

            if question := st.chat_input("Ask anything — I remember our full conversation..."):
                st.session_state.chat_history.append({"role": "user", "content": question})
                with st.spinner("🧠 Thinking..."):
                    answer, sources = get_answer(question, st.session_state.chat_history[:-1])
                st.session_state.chat_history.append({
                    "role": "assistant", "content": answer, "source_docs": sources})
                st.rerun()

        with tab2:
            active_chunks = get_active_chunks()
            current_active = sorted(st.session_state.active_docs)
            needs_refresh = (
                not st.session_state.auto_summary or
                sorted(st.session_state.summary_docs) != current_active
            )
            if needs_refresh:
                c1, c2, c3 = st.columns([1, 2, 1])
                with c2:
                    if st.button("✍️ Generate Summary", use_container_width=True):
                        with st.spinner("Generating..."):
                            st.session_state.auto_summary = generate_summary(active_chunks, st.session_state.active_docs)
                            st.session_state.summary_docs = current_active.copy()
                        st.rerun()
            else:
                st.markdown(f"""
                <div style="background:white;border:1px solid #e2e8f0;border-radius:16px;
                            padding:24px;box-shadow:0 4px 12px rgba(0,0,0,0.06)">
                    <div style="font-size:13px;line-height:1.9;color:#334155">
                        {st.session_state.auto_summary.replace(chr(10), '<br>')}
                    </div>
                </div>""", unsafe_allow_html=True)
                if st.button("🔄 Regenerate"):
                    with st.spinner("Regenerating..."):
                        st.session_state.auto_summary = generate_summary(active_chunks, st.session_state.active_docs)
                        st.session_state.summary_docs = current_active.copy()
                    st.rerun()

        with tab3:
            if not st.session_state.quiz_questions:
                st.markdown("""
                <div style="text-align:center;padding:30px 20px;color:#94a3b8">
                    <div style="font-size:48px;margin-bottom:12px">🎯</div>
                    <h3 style="color:#64748b">Test your knowledge!</h3>
                    <p style="font-size:13px">AI generates 5 questions from your active documents</p>
                </div>""", unsafe_allow_html=True)
                c1, c2, c3 = st.columns([1, 2, 1])
                with c2:
                    if st.button("🎯 Generate Quiz", use_container_width=True):
                        with st.spinner("🤔 Creating questions..."):
                            questions = generate_quiz(get_active_chunks())
                        if questions:
                            st.session_state.quiz_questions = questions
                            st.session_state.quiz_answers = {}
                            st.session_state.quiz_submitted = False
                            st.rerun()
                        else:
                            st.error("Couldn't generate quiz. Try again!")
            else:
                if not st.session_state.quiz_submitted:
                    st.markdown(f"**Answer all {len(st.session_state.quiz_questions)} questions then submit!**")
                    for i, q in enumerate(st.session_state.quiz_questions):
                        st.markdown(
                            f'<div class="quiz-card"><div class="quiz-q">Q{i+1}. {q["question"]}</div></div>',
                            unsafe_allow_html=True)
                        choice = st.radio("", [f"{k}: {v}" for k, v in q["options"].items()],
                                         key=f"q_{i}", label_visibility="collapsed")
                        if choice:
                            st.session_state.quiz_answers[i] = choice[0]
                    st.markdown("<br>", unsafe_allow_html=True)
                    c1, c2, c3 = st.columns([1, 2, 1])
                    with c2:
                        if st.button("✅ Submit Answers", use_container_width=True):
                            if len(st.session_state.quiz_answers) < len(st.session_state.quiz_questions):
                                st.warning("Please answer all questions first!")
                            else:
                                st.session_state.quiz_submitted = True
                                st.rerun()
                else:
                    correct = sum(1 for i, q in enumerate(st.session_state.quiz_questions)
                                  if st.session_state.quiz_answers.get(i) == q["answer"])
                    total = len(st.session_state.quiz_questions)
                    pct = int(correct / total * 100)
                    emoji = "🏆" if pct == 100 else "🎉" if pct >= 80 else "👍" if pct >= 60 else "📚"
                    st.markdown(f"""
                    <div class="score-box">
                        <div style="font-size:48px">{emoji}</div>
                        <div style="font-size:28px;font-weight:700;margin:8px 0">{correct}/{total}</div>
                        <div style="font-size:16px;opacity:0.9">You scored {pct}%</div>
                        <div style="font-size:13px;opacity:0.7;margin-top:4px">
                            {"Perfect score! 🌟" if pct==100 else "Great job!" if pct>=80
                             else "Good effort! Review and try again." if pct>=60 else "Keep studying!"}
                        </div>
                    </div>""", unsafe_allow_html=True)
                    for i, q in enumerate(st.session_state.quiz_questions):
                        user_ans = st.session_state.quiz_answers.get(i, "")
                        is_correct = user_ans == q["answer"]
                        correct_text = q["options"].get(q["answer"], "")
                        status = "✅" if is_correct else "❌"
                        result_html = (
                            '<div style="color:#15803d;font-size:13px;font-weight:600">✓ Correct!</div>'
                            if is_correct else
                            f'<div style="color:#dc2626;font-size:13px">✗ Your answer: {q["options"].get(user_ans,"?")}</div>'
                            f'<div style="color:#15803d;font-size:13px;font-weight:600">✓ Correct: {correct_text}</div>'
                        )
                        border = "#16a34a" if is_correct else "#dc2626"
                        st.markdown(
                            f'<div class="quiz-card" style="border-color:{border}">'
                            f'<div class="quiz-q">{status} Q{i+1}. {q["question"]}</div>'
                            f'{result_html}</div>',
                            unsafe_allow_html=True)
                    st.markdown("<br>", unsafe_allow_html=True)
                    c1, c2, c3 = st.columns([1, 2, 1])
                    with c2:
                        if st.button("🔄 Try Again", use_container_width=True):
                            st.session_state.quiz_questions = []
                            st.session_state.quiz_answers = {}
                            st.session_state.quiz_submitted = False
                            st.rerun()