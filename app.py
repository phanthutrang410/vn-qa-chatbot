import os
import re
import numpy as np
import streamlit as st

from main import (
    build_tfidf_matrix,
    load_all_questions_and_answers,
    normalize_text,
    tokenize_vi,
)
from sklearn.metrics.pairwise import cosine_similarity

# ── API key ──
# Không bao giờ ghi API key vào code / Git.
# Mặc định lấy từ biến môi trường GEMINI_API_KEY (khuyên dùng).
DEFAULT_GEMINI_API_KEY: str = os.environ.get("GEMINI_API_KEY", "").strip()

# ── Ngưỡng điểm ──
THRESHOLD_NO_MATCH = 0.05   # dưới mức này → thử small talk hoặc "không hiểu"
THRESHOLD_UNSURE  = 0.25   # dưới mức này → trả lời kèm cảnh báo + gợi ý





# ╔══════════════════════════════════════════════════════════════╗
# ║  CUSTOM CSS — giao diện đẹp, hiện đại                       ║
# ╚══════════════════════════════════════════════════════════════╝
def inject_custom_css():
    st.markdown("""
    <style>
    /* ── Import Google Font ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    /* ── Global ── */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* ── Header gradient ── */
    .header-container {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem 2rem 1.5rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 32px rgba(102, 126, 234, 0.25);
    }
    .header-container h1 {
        color: white;
        font-size: 1.8rem;
        font-weight: 700;
        margin: 0;
    }
    .header-container p {
        color: rgba(255,255,255,0.85);
        font-size: 0.95rem;
        margin: 0.4rem 0 0;
    }

    /* ── Sidebar ── */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1e1e2f 0%, #2d2d44 100%);
    }
    section[data-testid="stSidebar"] * {
        color: #e0e0e0 !important;
    }
    section[data-testid="stSidebar"] .stCheckbox label span {
        color: #e0e0e0 !important;
    }

    /* ── Chat messages ── */
    .stChatMessage {
        border-radius: 12px !important;
        margin-bottom: 0.6rem !important;
        padding: 0.8rem 1rem !important;
        animation: fadeIn 0.3s ease-in;
    }
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(8px); }
        to   { opacity: 1; transform: translateY(0); }
    }

    /* ── Expander cho debug info ── */
    .streamlit-expanderHeader {
        font-size: 0.8rem !important;
        color: #888 !important;
    }

    /* ── Suggestion pills ── */
    .suggestion-pill {
        display: inline-block;
        background: linear-gradient(135deg, #667eea22, #764ba222);
        border: 1px solid #667eea55;
        padding: 0.4rem 1rem;
        border-radius: 20px;
        margin: 0.25rem 0.3rem;
        font-size: 0.85rem;
        color: #667eea;
        cursor: default;
        transition: all 0.2s;
    }
    .suggestion-pill:hover {
        background: linear-gradient(135deg, #667eea44, #764ba244);
        box-shadow: 0 2px 8px rgba(102,126,234,0.2);
    }

    /* ── Score badge ── */
    .score-badge {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 12px;
        font-size: 0.75rem;
        font-weight: 600;
    }
    .score-high   { background: #d4edda; color: #155724; }
    .score-medium { background: #fff3cd; color: #856404; }
    .score-low    { background: #f8d7da; color: #721c24; }
    </style>
    """, unsafe_allow_html=True)


# ╔══════════════════════════════════════════════════════════════╗
# ║  Load dữ liệu (cache)                                       ║
# ╚══════════════════════════════════════════════════════════════╝
@st.cache_resource
def load_chatbot_model(csv_path: str):
    questions, answers = load_all_questions_and_answers(csv_path=csv_path)
    vectorizer, question_matrix = build_tfidf_matrix(questions)
    return questions, answers, vectorizer, question_matrix


# ╔══════════════════════════════════════════════════════════════╗
# ║  Tìm câu trả lời + top gợi ý                               ║
# ╚══════════════════════════════════════════════════════════════╝
def find_best_answer(user_query, questions, answers, vectorizer, question_matrix, top_k=3):
    if not user_query.strip():
        return None, None, 0.0, []

    user_vector = vectorizer.transform([user_query])
    sims = cosine_similarity(user_vector, question_matrix)[0]

    # Top-K indices
    top_indices = np.argsort(sims)[::-1][:top_k]

    best_index = top_indices[0]
    best_score = float(sims[best_index])

    # Gợi ý: lấy top-K câu hỏi khác (trừ câu tốt nhất)
    suggestions = []
    for idx in top_indices[1:]:
        if float(sims[idx]) > 0.05:
            suggestions.append(questions[idx])

    if best_score < THRESHOLD_NO_MATCH:
        return None, None, best_score, suggestions

    return questions[best_index], answers[best_index], best_score, suggestions


#====================================================================
def format_answer(user_query: str, matched_question: str, raw_answer: str, score: float) -> str:
    """
    Xử lý câu trả lời từ DB cho tự nhiên hơn, thêm ngữ cảnh.
    Được dùng khi KHÔNG bật RAG hoặc Gemini lỗi.
    """
    if score >= THRESHOLD_UNSURE:
        return raw_answer
    # Score trung bình (khớp nhưng không chắc chắn)
    return (
        f"Mình nghĩ câu trả lời có thể là:\n\n"
        f"> {raw_answer}\n\n"
        f"_Nếu chưa đúng ý bạn, thử hỏi cách khác nhé!_ 🤔"
    )


# ╔══════════════════════════════════════════════════════════════╗
# ║  Gọi Gemini viết lại (RAG)                                  ║
# ╚══════════════════════════════════════════════════════════════╝
def rewrite_with_gemini(
    api_key: str,
    user_query: str,
    matched_question: str,
    matched_answer: str,
) -> tuple[str | None, str | None]:
    """
    Trả về (rewritten_text, error_message).
    - Nếu thành công: (text, None)
    - Nếu lỗi: (None, "mô tả lỗi")
    Chỉ thử 1 lần. Nếu lỗi rate-limit → cache lại để không thử nữa.
    """
    if not api_key:
        return None, "Chưa có API key."

    # Nếu đã lỗi trước đó → skip luôn, không chờ
    if st.session_state.get("gemini_disabled"):
        return None, "Gemini tạm tắt do lỗi trước đó. Tắt/bật RAG để thử lại."

    try:
        import google.generativeai as genai

        genai.configure(api_key=api_key)
        model = genai.GenerativeModel("gemini-1.5-flash")
        prompt = (
            "Bạn là chatbot tiếng Việt thân thiện, trả lời ngắn gọn và tự nhiên.\n\n"
            f"Câu hỏi của người dùng: {user_query}\n\n"
            f"Thông tin từ cơ sở dữ liệu (câu hỏi tương tự): {matched_question}\n"
            f"Câu trả lời tương ứng: {matched_answer}\n\n"
            "Hãy trả lời người dùng dựa trên thông tin trên. "
            "Viết lại cho tự nhiên, thân thiện, có thể thêm chi tiết hợp lý. "
            "Chỉ trả lời nội dung, không giải thích thêm."
        )

        response = model.generate_content(prompt)
        if response and getattr(response, "text", None):
            return str(response.text).strip(), None
        return None, "Gemini trả về rỗng."

    except Exception as e:
        err_str = str(e)
        print(f"[Gemini ERROR] {type(e).__name__}: {e}")
        if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
            st.session_state["gemini_disabled"] = True
            return None, "⏳ Gemini bị rate limit. Đã tự tắt RAG cho phiên này."
        return None, f"Lỗi: {type(e).__name__}"


# ╔══════════════════════════════════════════════════════════════╗
# ║  Score badge HTML                                            ║
# ╚══════════════════════════════════════════════════════════════╝
def score_badge_html(score: float) -> str:
    if score >= THRESHOLD_UNSURE:
        cls, label = "score-high", "Khớp tốt"
    elif score >= THRESHOLD_NO_MATCH:
        cls, label = "score-medium", "Không chắc"
    else:
        cls, label = "score-low", "Không khớp"
    return f'<span class="score-badge {cls}">{label} — {score:.0%}</span>'


# ╔══════════════════════════════════════════════════════════════╗
# ║  MAIN APP                                                    ║
# ╚══════════════════════════════════════════════════════════════╝
def main():
    st.set_page_config(
        page_title="Vietnamese QA Chatbot",
        page_icon="💬",
        layout="centered",
    )
    inject_custom_css()

    # ── Header ──
    st.markdown("""
    <div class="header-container">
        <h1>💬 Chatbot Hỏi Đáp Tiếng Việt</h1>
        <p>Retrieval-based QA — Tìm kiếm câu trả lời từ hơn 100k cặp hỏi–đáp bằng TF‑IDF &amp; Cosine Similarity</p>
    </div>
    """, unsafe_allow_html=True)

    # ── Sidebar ──
    with st.sidebar:
        st.markdown("### ⚙️ Cài đặt")
        st.markdown("---")
        use_rag = st.toggle("🤖 Dùng RAG (Gemini viết lại)", value=True)
        st.caption("API key: ưu tiên đặt biến môi trường `GEMINI_API_KEY` (không commit lên Git).")
        api_key_input = st.text_input(
            "GEMINI_API_KEY (tuỳ chọn)",
            value="" if DEFAULT_GEMINI_API_KEY else "",
            placeholder="Dán API key ở đây nếu chưa set biến môi trường",
            type="password",
        )
        api_key: str = (api_key_input.strip() or DEFAULT_GEMINI_API_KEY).strip()
        if use_rag and not api_key:
            st.warning("⚠️ Chưa có API key → RAG sẽ không hoạt động.")
        if use_rag:
            if st.session_state.get("gemini_disabled"):
                st.warning("⚠️ Gemini bị rate limit. Nhấn nút bên dưới để thử lại.")
                if st.button("🔄 Thử kết nối lại Gemini"):
                    st.session_state["gemini_disabled"] = False
                    st.rerun()
            else:
                st.success("✅ RAG đang bật — Gemini sẽ viết lại câu trả lời.")
        st.markdown("---")
        st.markdown(
            "**Cách hoạt động:**\n"
            "1. Nhận câu hỏi của bạn\n"
            "2. Tìm câu hỏi giống nhất trong DB\n"
            "3. Trả câu trả lời tương ứng\n"
            "4. _(RAG)_ Gemini viết lại cho mượt"
        )
        st.markdown("---")
        if st.button("🗑️ Xoá lịch sử chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    # ── Load data ──
    csv_path = "data/vi-QA.csv"
    try:
        questions, answers, vectorizer, question_matrix = load_chatbot_model(csv_path)
    except Exception as exc:
        st.error(f"❌ Không thể tải dữ liệu từ `{csv_path}`: {exc}")
        return

    # ── Session state ──
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # ── Welcome message ──
    if not st.session_state.messages:
        with st.chat_message("assistant", avatar="🤖"):
            st.markdown(
                "**Xin chào!** 👋 Mình là chatbot hỏi đáp tiếng Việt.\n\n"
                "Hãy hỏi mình bất cứ điều gì — mình sẽ tìm câu trả lời "
                "phù hợp nhất từ cơ sở dữ liệu. Ví dụ:\n"
                '- _"Bạn thích ăn gì?"_\n'
                '- _"Hôm nay thời tiết thế nào?"_\n'
                '- _"Tại sao bầu trời có màu xanh?"_'
            )

    # ── Hiển thị lịch sử chat ──
    for msg in st.session_state.messages:
        avatar = "👤" if msg["role"] == "user" else "🤖"
        with st.chat_message(msg["role"], avatar=avatar):
            st.markdown(msg["content"])
            # Debug info
            if msg["role"] == "assistant" and msg.get("debug"):
                debug = msg["debug"]
                with st.expander("🔍 Chi tiết matching"):
                    st.markdown(score_badge_html(debug["score"]), unsafe_allow_html=True)
                    if debug.get("matched_question"):
                        st.markdown(f"**Câu hỏi khớp:** {debug['matched_question']}")
                    if debug.get("raw_answer"):
                        st.markdown(f"**Trả lời gốc từ DB:** {debug['raw_answer']}")
                # Gợi ý
                if msg.get("suggestions"):
                    st.markdown("**💡 Có thể bạn muốn hỏi:**")
                    pills_html = "".join(
                        f'<span class="suggestion-pill">{s}</span>'
                        for s in msg["suggestions"]
                    )
                    st.markdown(pills_html, unsafe_allow_html=True)

    # ── Chat input ──
    user_query = st.chat_input("Nhập câu hỏi tiếng Việt của bạn...")

    if user_query:
        # Hiển thị tin nhắn user
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user", avatar="👤"):
            st.markdown(user_query)

        # ── Bước 1: tìm trong DB bằng TF-IDF ──
        matched_q, raw_answer, score, suggestions = find_best_answer(
            user_query, questions, answers, vectorizer, question_matrix, top_k=4,
        )
        debug_info = {"score": score, "matched_question": matched_q, "raw_answer": raw_answer}

        if matched_q is None:
            bot_text = (
                "Xin lỗi, mình chưa tìm được câu trả lời phù hợp. 😅\n\n"
                "Bạn thử hỏi theo cách khác được không?"
            )
        else:
            # ── Bước 2: dùng Gemini viết lại nếu RAG bật ──
            if use_rag and api_key:
                rewritten, gemini_err = rewrite_with_gemini(api_key, user_query, matched_q, raw_answer or "")
                if rewritten:
                    bot_text = rewritten
                else:
                    fallback = format_answer(user_query, matched_q, raw_answer or "", score)
                    bot_text = f"{fallback}\n\n---\n⚠️ _Lỗi RAG: {gemini_err}_"
            else:
                bot_text = format_answer(user_query, matched_q, raw_answer or "", score)

        # Lưu + hiển thị
        score = debug_info["score"]
        msg_data = {
            "role": "assistant",
            "content": bot_text,
            "debug": debug_info,
            "suggestions": suggestions if score < THRESHOLD_UNSURE else [],
        }
        st.session_state.messages.append(msg_data)

        with st.chat_message("assistant", avatar="🤖"):
            st.markdown(bot_text)
            with st.expander("🔍 Chi tiết matching"):
                st.markdown(score_badge_html(score), unsafe_allow_html=True)
                if debug_info.get("matched_question"):
                    st.markdown(f"**Câu hỏi khớp:** {debug_info['matched_question']}")
                if debug_info.get("raw_answer"):
                    st.markdown(f"**Trả lời gốc từ DB:** {debug_info['raw_answer']}")
            if msg_data["suggestions"]:
                st.markdown("**💡 Có thể bạn muốn hỏi:**")
                pills_html = "".join(
                    f'<span class="suggestion-pill">{s}</span>'
                    for s in msg_data["suggestions"]
                )
                st.markdown(pills_html, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
