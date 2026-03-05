# Chatbot Hỏi Đáp Tiếng Việt

Chatbot hỏi đáp tiếng Việt sử dụng TF-IDF + Cosine Similarity, có thể bật thêm RAG (Gemini) để viết lại câu trả lời.

## Cấu trúc

```
├── main.py              # Xử lý text, TF-IDF, chatbot CLI
├── app.py               # Giao diện Streamlit
├── requirements.txt
└── data/
    └── vi-QA.csv        # ~110k câu hỏi-đáp
```

## Chạy

```bash
pip install -r requirements.txt
streamlit run app.py
```

Mở `http://localhost:8501`

### Bật RAG

Set biến môi trường rồi chạy:

```powershell
$env:GEMINI_API_KEY = "your_key_here"
streamlit run app.py
```

Hoặc dán key vào sidebar.

## Cách hoạt động

1. Nhập câu hỏi tiếng Việt
2. Chuẩn hóa (lowercase, bỏ ký tự đặc biệt, tách từ)
3. Chuyển thành vector TF-IDF
4. Tính Cosine Similarity với tất cả câu hỏi trong dataset
5. Trả câu trả lời có score cao nhất

## Dataset

`data/vi-QA.csv` gồm 2 cột: `question` và `answers`.
