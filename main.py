import re

try:
    import pandas as pd
except ImportError:
    pd = None

try:
    from underthesea import word_tokenize
except ImportError:
    word_tokenize = None

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def normalize_text(text):
    """Chuẩn hóa câu: lowercase, bỏ ký tự đặc biệt, gom khoảng trắng."""
    text = text.lower().strip()
    text = re.sub(
        r"[^0-9a-zàáảãạăắằẳẵặâấầẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵđ\s]",
        " ", text
    )
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize_vi(text):
    """Tách từ tiếng Việt, ưu tiên underthesea."""
    if word_tokenize is not None:
        try:
            return word_tokenize(text)
        except Exception:
            pass
    return text.split()


def preprocess_text(text):
    """Normalize + tokenize."""
    norm = normalize_text(text)
    tokens = tokenize_vi(norm)
    return norm, tokens


def load_all_questions_and_answers(csv_path):
    """Đọc toàn bộ câu hỏi + câu trả lời từ CSV."""
    if pd is None:
        raise RuntimeError("Cần cài pandas trước. Chạy: pip install -r requirements.txt")
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["question", "answers"])
    questions = df["question"].astype(str).tolist()
    answers = df["answers"].astype(str).tolist()
    return questions, answers


def build_tfidf_matrix(texts):
    """Xây ma trận TF-IDF từ danh sách câu."""
    vectorizer = TfidfVectorizer(
        tokenizer=tokenize_vi,
        preprocessor=normalize_text
    )
    matrix = vectorizer.fit_transform(texts)
    return vectorizer, matrix


def most_similar_question(user_query, questions):
    """Tìm câu hỏi giống nhất trong danh sách."""
    vectorizer, question_matrix = build_tfidf_matrix(questions)
    user_vector = vectorizer.transform([user_query])
    sims = cosine_similarity(user_vector, question_matrix)[0]
    best_idx = int(sims.argmax())
    best_score = float(sims[best_idx])
    return questions[best_idx], best_score


# ============ MAIN (chạy chatbot CLI) ============

def main():
    csv_path = "data/vi-QA.csv"

    # Demo tiền xử lý
    print("=== Demo tiền xử lý ===")
    samples = [
        "Chào bạn!!!",
        "Bạn thích chơi gì?",
        "Hôm nay, Trang đang ăn kem uống nước ngọt hehe ",
    ]
    for s in samples:
        norm, tokens = preprocess_text(s)
        print(f"  {s} -> {tokens}")

    # Load dữ liệu
    print("\n=== Chatbot ===")
    try:
        all_questions, all_answers = load_all_questions_and_answers(csv_path)
    except Exception as e:
        print(f"Lỗi đọc dữ liệu: {e}")
        return

    vectorizer, question_matrix = build_tfidf_matrix(all_questions)

    print(f"Đã load {len(all_questions)} câu hỏi. Gõ 'quit' để thoát.\n")
    while True:
        user_input = input("Bạn: ").strip()
        if user_input.lower() in ("quit", "exit"):
            print("Bot: Tạm biệt!")
            break

        user_vector = vectorizer.transform([user_input])
        sims = cosine_similarity(user_vector, question_matrix)[0]
        best_idx = int(sims.argmax())
        best_score = float(sims[best_idx])

        if best_score < 0.1:
            print("Bot: Xin lỗi, mình chưa hiểu. Bạn thử hỏi cách khác?")
            continue

        print(f"Bot: {all_answers[best_idx]}  (score={best_score:.2f})")


if __name__ == "__main__":
    main()
