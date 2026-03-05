import re
from dataclasses import dataclass
from typing import List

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


@dataclass(frozen=True)
class PreprocessResult:
    # Lưu lại toàn bộ thông tin sau khi tiền xử lý một câu
    original_text: str      # Câu gốc người dùng / trong dữ liệu
    normalized_text: str    # Câu sau khi đã lower + xóa ký tự thừa
    tokens: List[str]       # Danh sách từ sau khi tách từ tiếng Việt


def normalize_text(text: str) -> str:
    # 1) Đưa toàn bộ câu về chữ thường, bỏ khoảng trắng thừa ở đầu/cuối
    lowered: str = text.lower().strip()

    # 2) Giữ lại chữ cái (kể cả có dấu tiếng Việt) + số + khoảng trắng
    #    Xóa các dấu câu kiểu ! ? , . và ký tự lạ cho đỡ nhiễu
    cleaned: str = re.sub(
        pattern=r"[^0-9a-zàáảãạăắằẳẵặâấầẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵđ\s]",
        repl=" ",
        string=lowered,
    )

    # 3) Gom nhiều khoảng trắng liên tiếp thành 1 khoảng trắng
    normalized_spaces: str = re.sub(pattern=r"\s+", repl=" ", string=cleaned).strip()
    return normalized_spaces


def tokenize_vi(normalized_text: str) -> List[str]:
    # Ưu tiên dùng underthesea để tách từ ghép tiếng Việt (máy_tính, hôm_nay, …)
    if word_tokenize is not None:
        try:
            tokens: List[str] = word_tokenize(normalized_text)
            return tokens
        except Exception:
            # Nếu underthesea lỗi (hiếm khi) thì rơi xuống cách đơn giản ở dưới
            pass

    # Trường hợp không cài underthesea: tách đơn giản theo dấu cách
    fallback_tokens: List[str] = normalized_text.split()
    return fallback_tokens


def preprocess_text(text: str) -> PreprocessResult:
    # Hàm tiện lợi: nhận 1 câu, trả về cả 3 thứ (gốc, đã chuẩn hóa, tokens)
    normalized_text: str = normalize_text(text)
    tokens: List[str] = tokenize_vi(normalized_text)
    return PreprocessResult(
        original_text=text,
        normalized_text=normalized_text,
        tokens=tokens,
    )


def load_sample_questions(csv_path: str, limit: int) -> List[str]:
    # Đọc một vài câu hỏi đầu tiên từ file CSV để demo
    if pd is None:
        raise RuntimeError("Missing dependency: pandas. Install requirements.txt first.")

    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["question"])
    questions: List[str] = df["question"].astype(str).head(limit).tolist()
    return questions


def load_all_questions_and_answers(csv_path: str) -> tuple[List[str], List[str]]:
    """
    Đọc toàn bộ file vi-QA.csv và tách riêng danh sách câu hỏi + câu trả lời.
    Đây sẽ là dữ liệu chính cho chatbot retrieval-based.
    """
    if pd is None:
        raise RuntimeError("Missing dependency: pandas. Install requirements.txt first.")

    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["question", "answers"])
    questions: List[str] = df["question"].astype(str).tolist()
    answers: List[str] = df["answers"].astype(str).tolist()
    return questions, answers


def build_tfidf_matrix(texts: List[str]) -> tuple[TfidfVectorizer, any]:
    # Xây ma trận TF‑IDF cho một danh sách câu (mỗi câu là một document)
    vectorizer = TfidfVectorizer(
        tokenizer=tokenize_vi,      # dùng hàm tách từ tiếng Việt của mình
        preprocessor=normalize_text # dùng luôn bước chuẩn hóa phía trên
    )
    matrix = vectorizer.fit_transform(texts)
    return vectorizer, matrix


def most_similar_question(
    user_query: str,
    questions: List[str],
) -> tuple[str, float]:
    """
    Nhận vào 1 câu hỏi của người dùng + danh sách câu hỏi trong dữ liệu.
    Trả về: (câu hỏi giống nhất trong dữ liệu, điểm giống nhau).
    """
    vectorizer, question_matrix = build_tfidf_matrix(questions)

    # Biến câu hỏi của người dùng thành vector TF‑IDF
    user_vector = vectorizer.transform([user_query])

    # Tính cosine similarity giữa vector của user và tất cả câu hỏi trong dữ liệu
    similarities = cosine_similarity(user_vector, question_matrix)[0]

    # Lấy vị trí câu có độ giống nhau lớn nhất
    best_index: int = int(similarities.argmax())
    best_score: float = float(similarities[best_index])
    return questions[best_index], best_score


def main() -> None:
    # Phần 1: demo tiền xử lý trên một vài câu tự đặt cho dễ quan sát
    print("Step 1 - Text preprocessing & Vietnamese tokenization")

    sample_texts: List[str] = [
        "Chào bạn!!!",
        "Bạn thích chơi gì?",
        "Hôm nay, Trang đang ăn kem uống nước ngọt hehe ",
        "Trang đang làm AI.",
    ]

    for text in sample_texts:
        result: PreprocessResult = preprocess_text(text)
        print("\n---")
        print(f"Original:   {result.original_text}")
        print(f"Normalized: {result.normalized_text}")
        print(f"Tokens:     {result.tokens}")

    # Phần 2: áp dụng y hệt quy trình trên vài câu thật từ file vi-QA.csv
    csv_path: str = "data/vi-QA.csv"
    try:
        questions: List[str] = load_sample_questions(csv_path=csv_path, limit=3)
    except Exception as exc:
        print(f"\n(Could not read {csv_path}: {exc})")
        return

    print("\n---")
    print(f"Sample questions from {csv_path}:")
    for question in questions:
        result: PreprocessResult = preprocess_text(question)
        print(f"- {question} -> {result.tokens}")

    # Phần 3: demo TF‑IDF + cosine similarity trên chính 3 câu hỏi ở trên
    print("\nStep 2 - TF‑IDF + cosine similarity (demo nhỏ)")
    demo_query = "Sao mày thích bạn đó?"
    best_question, score = most_similar_question(user_query=demo_query, questions=questions)

    print(f"\nCâu người dùng hỏi (demo): {demo_query}")
    print(f"Câu giống nhất trong 3 câu sample: {best_question!r}")
    print(f"Điểm giống nhau (cosine similarity): {score:.3f}")

    # Phần 4: chatbot đơn giản với toàn bộ vi-QA.csv
    print("\nStep 3 - Simple retrieval-based chatbot")
    try:
        all_questions, all_answers = load_all_questions_and_answers(csv_path=csv_path)
    except Exception as exc:
        print(f"Không thể đọc toàn bộ dữ liệu từ {csv_path}: {exc}")
        return

    # Xây TF‑IDF cho tất cả câu hỏi trong dữ liệu
    vectorizer, question_matrix = build_tfidf_matrix(all_questions)

    print("Nhập câu hỏi tiếng Việt của bạn (gõ 'quit' để thoát).")
    while True:
        user_query = input("\nBạn: ").strip()
        if user_query.lower() in {"quit", "exit"}:
            print("Bot: Tạm biệt nhé!")
            break

        # Biến câu hỏi của người dùng thành vector và tính độ giống nhau
        user_vector = vectorizer.transform([user_query])
        similarities = cosine_similarity(user_vector, question_matrix)[0]
        best_index: int = int(similarities.argmax())
        best_score: float = float(similarities[best_index])

        # Ngưỡng đơn giản: nếu điểm quá thấp thì coi như không hiểu
        if best_score < 0.1:
            print("Bot: Xin lỗi, mình chưa hiểu câu hỏi này. Bạn thử hỏi cách khác được không?")
            continue

        best_question = all_questions[best_index]
        best_answer = all_answers[best_index]
        print(f"Bot (matched: {best_question!r}, score={best_score:.3f}): {best_answer}")


if __name__ == "__main__":
    main()
