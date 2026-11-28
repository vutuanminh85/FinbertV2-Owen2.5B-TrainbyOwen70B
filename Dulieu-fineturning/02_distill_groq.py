import json
import os
import re
import time
from openai import OpenAI, RateLimitError, APIError
from tqdm import tqdm

# ==================== CẤU HÌNH ====================
INPUT_FILE = "data/raw_scraped.json"
OUTPUT_FILE = "data/dataset_qwen.jsonl"
CHECKPOINT_FILE = "data/processed_links.txt"

GROQ_MODEL = "llama-3.3-70b-versatile"

SLEEP_BETWEEN_CALLS = 2.2  # Giữ nhịp gọi ổn định để tránh chạm giới hạn RPM
MAX_RETRIES = 5

# System Prompt khớp 100% với Modelfile Ollama và Cell kiểm thử trên Google Colab
SYSTEM_PROMPT = (
    "Bạn là chuyên gia phân tích cảm xúc tài chính cho thị trường chứng khoán Việt Nam (VN30). "
    "Hãy đọc kỹ và đối chiếu tiêu đề cùng đoạn tóm tắt bài báo để đánh giá sắc thái tác động "
    "lên doanh nghiệp mục tiêu. BẮT BUỘC chỉ trả về duy nhất một đối tượng JSON hợp lệ "
    "(không giải thích thêm, không bọc markdown) gồm 5 trường: "
    "target_entity, sentiment_score, classification, confidence, reasoning_vi."
)

TEACHER_INSTRUCTION = """
Hãy đánh giá tin tức tài chính dưới đây và trả về DUY NHẤT một đối tượng JSON đúng schema:
{
  "target_entity": "<Mã cổ phiếu viết hoa như FPT, VCB, HPG... hoặc VN30 / VN-Index nếu là tin vĩ mô chung>",
  "sentiment_score": <số thực từ -1.0 (rất tiêu cực) đến 1.0 (rất tích cực), 0.0 là trung lập>,
  "classification": "<CHỈ chọn 1 trong 3 giá trị: Positive | Negative | Neutral>",
  "confidence": <số thực độ tin cậy từ 0.0 đến 1.0>,
  "reasoning_vi": "<1 câu tiếng Việt ngắn gọn nêu rõ nguyên nhân tài chính dẫn đến điểm số>"
}
"""

VALID_CLASSES = {"Positive", "Negative", "Neutral"}


def load_processed_keys(filepath: str) -> set:
    if not os.path.exists(filepath):
        return set()
    with open(filepath, "r", encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip()}


def mark_processed(filepath: str, key: str) -> None:
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "a", encoding="utf-8") as f:
        f.write(key + "\n")


def extract_and_validate_json(raw_text: str) -> dict | None:
    """Bóc tách và kiểm tra nghiêm ngặt đủ 5 trường JSON đầu ra."""
    if not raw_text:
        return None

    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text.strip(), flags=re.IGNORECASE)
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not match:
        return None

    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None

    required_keys = {
        "target_entity",
        "sentiment_score",
        "classification",
        "confidence",
        "reasoning_vi",
    }
    if not required_keys.issubset(data.keys()):
        return None

    try:
        score = round(float(data["sentiment_score"]), 3)
        conf = round(float(data["confidence"]), 3)
    except (ValueError, TypeError):
        return None

    cls = str(data["classification"]).strip()
    if cls not in VALID_CLASSES:
        return None
    if not (-1.0 <= score <= 1.0) or not (0.0 <= conf <= 1.0):
        return None

    entity = str(data["target_entity"]).strip().upper()
    reason = str(data["reasoning_vi"]).strip()
    if not entity or not reason:
        return None

    return {
        "target_entity": entity,
        "sentiment_score": score,
        "classification": cls,
        "confidence": conf,
        "reasoning_vi": reason,
    }


def call_groq_70b(client: OpenAI, user_content: str) -> dict | None:
    """Gọi Groq API (Llama 3.3 70B) kèm cơ chế tự thử lại khi gặp lỗi 429 hoặc lỗi mạng."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.chat.completions.create(
                model=GROQ_MODEL,
                temperature=0.1,
                max_tokens=300,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT + "\n" + TEACHER_INSTRUCTION},
                    {"role": "user", "content": user_content},
                ],
            )
            raw_output = response.choices[0].message.content
            parsed = extract_and_validate_json(raw_output)
            if parsed:
                return parsed
            print(f"  [CẢNH BÁO] JSON sai schema (lần {attempt}/{MAX_RETRIES}), thử lại...")

        except RateLimitError:
            wait_sec = min(60, 5 * (2 ** (attempt - 1)))
            print(f"  [RATE LIMIT 429] Tạm dừng {wait_sec}s rồi chạy tiếp...")
            time.sleep(wait_sec)
        except APIError as e:
            wait_sec = 5 * attempt
            print(f"  [API ERROR] {e} -> Chờ {wait_sec}s...")
            time.sleep(wait_sec)
        except Exception as e:
            print(f"  [LỖI KHÔNG XÁC ĐỊNH] {e}")
            return None

    return None


def main():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "Thiếu biến môi trường GROQ_API_KEY. Hãy chạy: $env:GROQ_API_KEY='gsk_...'"
        )

    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(
            f"Không tìm thấy '{INPUT_FILE}'. Hãy chạy 01_scrape_rss.py trước."
        )

    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        articles = json.load(f)

    processed_keys = load_processed_keys(CHECKPOINT_FILE)
    pending = [
        a for a in articles
        if (a.get("link") or a.get("title", "")) not in processed_keys
    ]

    print(f"Model: {GROQ_MODEL}")
    print(f"Tổng số bài: {len(articles)} | Đã xử lý: {len(processed_keys)} | Còn lại: {len(pending)}")
    if not pending:
        print("Tất cả bài báo đã được dán nhãn xong!")
        return

    client = OpenAI(
        api_key=api_key,
        base_url="https://api.groq.com/openai/v1",
    )

    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    success_count = 0
    fail_count = 0

    with open(OUTPUT_FILE, "a", encoding="utf-8") as out_f:
        for art in tqdm(pending, desc="Distilling via Llama-3.3-70B"):
            title = art.get("title", "").strip()
            summary = art.get("summary", "").strip()
            unique_key = art.get("link") or title

            user_content = f"Tiêu đề: {title}\nTóm tắt: {summary}"
            labeled_json = call_groq_70b(client, user_content)

            if labeled_json:
                chatml_record = {
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_content},
                        {
                            "role": "assistant",
                            "content": json.dumps(labeled_json, ensure_ascii=False),
                        },
                    ]
                }
                out_f.write(json.dumps(chatml_record, ensure_ascii=False) + "\n")
                out_f.flush()
                mark_processed(CHECKPOINT_FILE, unique_key)
                success_count += 1
            else:
                fail_count += 1

            time.sleep(SLEEP_BETWEEN_CALLS)

    print(f"\nHOÀN TẤT! Thành công: {success_count} | Bỏ qua/Lỗi: {fail_count}")
    print(f"File huấn luyện sẵn sàng tại: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()