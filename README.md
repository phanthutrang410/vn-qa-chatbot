# 💬 Chatbot Hỏi Đáp Tiếng Việt (Retrieval-based + RAG)

Chatbot hỏi đáp tiếng Việt:

- **Retrieval**: dùng **TF-IDF + Cosine Similarity** để tìm câu trả lời từ bộ dữ liệu hơn **110,000 cặp hỏi–đáp**.
- **(Tuỳ chọn) RAG**: sau khi retrieve được câu trả lời, gọi **Gemini** để viết lại câu trả lời tự nhiên hơn.

##  Cấu trúc

```
├── main.py              # Tiền xử lý, TF-IDF, chatbot CLI
├── app.py               # Giao diện web (Streamlit)
├── requirements.txt
    └── data/
        └── vi-QA.csv        # Dataset ~110k cặp (question, answers)
```

## 🚀 Cài đặt & Chạy

```bash
pip install -r requirements.txt
streamlit run app.py
```

Mở trình duyệt tại `http://localhost:8501`

### Bật RAG (Gemini)

- Cách 1 (khuyên dùng): đặt biến môi trường `GEMINI_API_KEY` rồi chạy app.

PowerShell:

```powershell
$env:GEMINI_API_KEY = "AIzaSy..."
streamlit run app.py
```

- Cách 2: dán API key vào ô `GEMINI_API_KEY (tuỳ chọn)` trong sidebar.

## 🛠️ Công nghệ

| Thành phần | Công nghệ |
|---|---|
| Tiền xử lý tiếng Việt | Regex + [underthesea](https://github.com/undertheseanlp/underthesea) |
| Biểu diễn văn bản | TF-IDF (scikit-learn) |
| So khớp câu hỏi | Cosine Similarity |
| Giao diện | Streamlit |

## ⚙️ Cách hoạt động

1. Người dùng nhập câu hỏi tiếng Việt
2. Hệ thống **chuẩn hóa** câu hỏi (lowercase, xóa ký tự đặc biệt, tách từ tiếng Việt)
3. Biến câu hỏi thành **vector TF-IDF**
4. Tính **Cosine Similarity** với tất cả câu hỏi trong dataset
5. Trả về câu trả lời tương ứng với câu hỏi có **score cao nhất**

## 📊 Dataset

File `data/vi-QA.csv` gồm 2 cột:

| Cột | Mô tả |
|---|---|
| `question` | Câu hỏi tiếng Việt |
| `answers` | Câu trả lời tương ứng |
