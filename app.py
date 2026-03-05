import os
import numpy as np
import streamlit as st
from main import build_tfidf_matrix, load_all_questions_and_answers
from sklearn.metrics.pairwise import cosine_similarity

# Lấy API key từ biến môi trường
DEFAULT_GEMINI_KEY = os.environ.get("GEMINI_API_KEY", "").strip()

# Ngưỡng
THRESHOLD_NO_MATCH = 0.05
THRESHOLD_UNSURE = 0.25


# ========== CSS ==========
def inject_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .header-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem; border-radius: 16px; margin-bottom: 1.5rem;
        box-shadow: 0 8px 32px rgba(102, 126, 234, 0.25);
    }
    .header-box h1 { color: white; font-size: 1.8rem; font-weight: 700; margin: 0; }
    .header-box p { color: rgba(255,255,255,0.85); font-size: 0.95rem; margin: 0.4rem 0 0; }

    section[data-testid="stSidebar"] { background: linear-gradient(180deg, #1e1e2f, #2d2d44); }
    section[data-testid="stSidebar"] * { color: #e0e0e0 !important; }

    .stChatMessage {
        border-radius: 12px !important; margin-bottom: 0.6rem !important;
        padding: 0.8rem 1rem !important; animation: fadeIn 0.3s ease-in;
    }
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(8px); }
        to   { opacity: 1; transform: translateY(0); }
    }

    .suggestion-pill {
        display: inline-block;
        background: linear-gradient(135deg, #667eea22, #764ba222);
        border: 1px solid #667eea55;
        padding: 0.4rem 1rem; border-radius: 20px;
        margin: 0.25rem 0.3rem; font-size: 0.85rem;
        color: #667eea; cursor: default;
    }
    .suggestion-pill:hover {
        background: linear-gradient(135deg, #667eea44, #764ba244);
    }

    .score-badge {
        display: inline-block; padding: 2px 10px;
        border-radius: 12px; font-size: 0.75rem; font-weight: 600;
    }
    .score-high   { background: #d4edda; color: #155724; }
    .score-medium { background: #fff3cd; color: #856404; }
    .score-low    { background: #f8d7da; color: #721c24; }
    </style>
    """, unsafe_allow_html=True)


# ========== Load dữ liệu (cache) ==========
@st.cache_resource
def load_model(csv_path):
    questions, answers = load_all_questions_and_answers(csv_path)
    vectorizer, matrix = build_tfidf_matrix(questions)
    return questions, answers, vectorizer, matrix


# ========== Tìm câu trả lời ==========
def find_best_answer(query, questions, answers, vectorizer, matrix, top_k=3):
    if not query.strip():
        return None, None, 0.0, []

    vec = vectorizer.transform([query])
    sims = cosine_similarity(vec, matrix)[0]
    top_idx = np.argsort(sims)[::-1][:top_k]

    best = top_idx[0]
    best_score = float(sims[best])

    # gợi ý top-k (trừ câu tốt nhất)
    suggestions = []
    for i in top_idx[1:]:
        if sims[i] > 0.05:
            suggestions.append(questions[i])

    if best_score < THRESHOLD_NO_MATCH:
        return None, None, best_score, suggestions

    return questions[best], answers[best], best_score, suggestions


def format_answer(raw_answer, score):
    """Format câu trả lời tùy theo score."""
    if score >= THRESHOLD_UNSURE:
        return raw_answer
    return (
        f"Mình nghĩ câu trả lời có thể là:\n\n"
        f"> {raw_answer}\n\n"
        f"_Nếu chưa đúng ý, thử hỏi cách khác nhé!_ 🤔"
    )


# ========== Gọi Gemini (RAG) ==========
def rewrite_with_gemini(api_key, user_query, matched_q, matched_ans):
    """Gọi Gemini viết lại câu trả lời. Return (text, error)."""
    if not api_key:
        return None, "Chưa có API key."

    if st.session_state.get("gemini_disabled"):
        return None, "Gemini tạm tắt do lỗi trước đó."

    try:
        import google.generativeai as genai
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel("gemini-1.5-flash")

        prompt = (
            "Bạn là chatbot tiếng Việt thân thiện, trả lời ngắn gọn tự nhiên.\n\n"
            f"Câu hỏi: {user_query}\n"
            f"Câu hỏi tương tự trong DB: {matched_q}\n"
            f"Câu trả lời: {matched_ans}\n\n"
            "Viết lại câu trả lời cho tự nhiên, thân thiện. Chỉ trả lời nội dung."
        )
        resp = model.generate_content(prompt)
        if resp and getattr(resp, "text", None):
            return str(resp.text).strip(), None
        return None, "Gemini trả về rỗng."

    except Exception as e:
        err = str(e)
        if "429" in err or "RESOURCE_EXHAUSTED" in err:
            st.session_state["gemini_disabled"] = True
            return None, "Gemini bị rate limit, đã tắt RAG."
        return None, f"Lỗi: {type(e).__name__}"


def score_badge(score):
    if score >= THRESHOLD_UNSURE:
        cls, label = "score-high", "Khớp tốt"
    elif score >= THRESHOLD_NO_MATCH:
        cls, label = "score-medium", "Không chắc"
    else:
        cls, label = "score-low", "Không khớp"
    return f'<span class="score-badge {cls}">{label} — {score:.0%}</span>'


# ========== APP ==========
def main():
    st.set_page_config(page_title="Vietnamese QA Chatbot", page_icon="💬", layout="centered")
    inject_css()

    # Header
    st.markdown("""
    <div class="header-box">
        <h1>💬 Chatbot Hỏi Đáp Tiếng Việt</h1>
        <p>Tìm câu trả lời từ hơn 100k cặp hỏi–đáp bằng TF-IDF & Cosine Similarity</p>
    </div>
    """, unsafe_allow_html=True)

    # Sidebar
    with st.sidebar:
        st.markdown("### ⚙️ Cài đặt")
        st.markdown("---")

        use_rag = st.toggle("🤖 Dùng RAG (Gemini viết lại)", value=True)
        api_input = st.text_input(
            "GEMINI_API_KEY", value="",
            placeholder="Dán API key nếu chưa set biến môi trường",
            type="password",
        )
        api_key = (api_input.strip() or DEFAULT_GEMINI_KEY).strip()

        if use_rag and not api_key:
            st.warning("⚠️ Chưa có API key → RAG không hoạt động.")
        if use_rag:
            if st.session_state.get("gemini_disabled"):
                st.warning("⚠️ Gemini bị rate limit.")
                if st.button("🔄 Thử lại"):
                    st.session_state["gemini_disabled"] = False
                    st.rerun()
            else:
                st.success("✅ RAG đang bật")

        st.markdown("---")
        st.markdown(
            "**Cách hoạt động:**\n"
            "1. Nhận câu hỏi\n"
            "2. Tìm câu giống nhất trong DB\n"
            "3. Trả câu trả lời tương ứng\n"
            "4. _(RAG)_ Gemini viết lại cho mượt"
        )
        st.markdown("---")
        if st.button("🗑️ Xoá lịch sử", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    # Load data
    csv_path = "data/vi-QA.csv"
    try:
        questions, answers, vectorizer, matrix = load_model(csv_path)
    except Exception as e:
        st.error(f"Không tải được dữ liệu: {e}")
        return

    # Session
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Tin nhắn đầu
    if not st.session_state.messages:
        with st.chat_message("assistant", avatar="🤖"):
            st.markdown(
                "**Xin chào!** 👋 Mình là chatbot hỏi đáp tiếng Việt.\n\n"
                "Hãy hỏi mình bất cứ điều gì nhé!"
            )

    # Hiển thị lịch sử
    for msg in st.session_state.messages:
        avatar = "👤" if msg["role"] == "user" else "🤖"
        with st.chat_message(msg["role"], avatar=avatar):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("debug"):
                d = msg["debug"]
                with st.expander("🔍 Chi tiết matching"):
                    st.markdown(score_badge(d["score"]), unsafe_allow_html=True)
                    if d.get("matched_question"):
                        st.markdown(f"**Câu hỏi khớp:** {d['matched_question']}")
                    if d.get("raw_answer"):
                        st.markdown(f"**Trả lời gốc:** {d['raw_answer']}")
                if msg.get("suggestions"):
                    st.markdown("**💡 Có thể bạn muốn hỏi:**")
                    pills = "".join(f'<span class="suggestion-pill">{s}</span>' for s in msg["suggestions"])
                    st.markdown(pills, unsafe_allow_html=True)

    # Chat input
    user_query = st.chat_input("Nhập câu hỏi tiếng Việt...")

    if user_query:
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user", avatar="👤"):
            st.markdown(user_query)

        # Tìm câu trả lời
        matched_q, raw_ans, score, suggestions = find_best_answer(
            user_query, questions, answers, vectorizer, matrix, top_k=4
        )
        debug = {"score": score, "matched_question": matched_q, "raw_answer": raw_ans}

        if matched_q is None:
            bot_text = "Xin lỗi, mình chưa tìm được câu trả lời phù hợp. 😅\n\nThử hỏi cách khác?"
        else:
            if use_rag and api_key:
                rewritten, err = rewrite_with_gemini(api_key, user_query, matched_q, raw_ans or "")
                if rewritten:
                    bot_text = rewritten
                else:
                    bot_text = format_answer(raw_ans or "", score)
                    bot_text += f"\n\n---\n⚠️ _Lỗi RAG: {err}_"
            else:
                bot_text = format_answer(raw_ans or "", score)

        # Lưu và hiển thị
        msg_data = {
            "role": "assistant",
            "content": bot_text,
            "debug": debug,
            "suggestions": suggestions if score < THRESHOLD_UNSURE else [],
        }
        st.session_state.messages.append(msg_data)

        with st.chat_message("assistant", avatar="🤖"):
            st.markdown(bot_text)
            with st.expander("🔍 Chi tiết matching"):
                st.markdown(score_badge(score), unsafe_allow_html=True)
                if debug.get("matched_question"):
                    st.markdown(f"**Câu hỏi khớp:** {debug['matched_question']}")
                if debug.get("raw_answer"):
                    st.markdown(f"**Trả lời gốc:** {debug['raw_answer']}")
            if msg_data["suggestions"]:
                st.markdown("**💡 Có thể bạn muốn hỏi:**")
                pills = "".join(f'<span class="suggestion-pill">{s}</span>' for s in msg_data["suggestions"])
                st.markdown(pills, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
