"""
predict.py - Pipeline suy luận (Inference) cho bài toán phân loại cảm xúc đánh giá khách sạn.
Hỗ trợ:
1. Dự đoán bằng mô hình Baseline (TF-IDF + Logistic Regression).
2. Dự đoán bằng mô hình Fine-tuned BERT (kèm độ tin cậy và chi tiết bẻ từ WordPiece).
Sử dụng cấu hình tập trung từ src/config.py.
"""

import os
import sys
from pathlib import Path
from threading import Lock
import joblib
import numpy as np

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

# Đảm bảo repository root luôn có trong sys.path khi chạy trực tiếp hoặc dạng module
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

# Import cấu hình tập trung
from src.config import (
    MODEL_NAME,
    MAX_LENGTH,
    BASELINE_MODEL_PATH,
    BERT_BEST_MODEL_DIR
)

from src.data import clean_text_minimal

_BASELINE_PIPELINE = None
_BERT_LOCK = Lock()
_BERT_CACHE = None

def load_baseline():
    global _BASELINE_PIPELINE
    if _BASELINE_PIPELINE is None:
        if not os.path.exists(BASELINE_MODEL_PATH):
            raise FileNotFoundError(f"Không tìm thấy mô hình baseline tại: {BASELINE_MODEL_PATH}. Hãy chạy train_baseline.py trước!")
        _BASELINE_PIPELINE = joblib.load(BASELINE_MODEL_PATH)
    return _BASELINE_PIPELINE

def predict_baseline(text: str):
    """
    Dự đoán cảm xúc bằng mô hình TF-IDF + Logistic Regression.
    """
    pipeline = load_baseline()
    text = clean_text_minimal(text)
    if not text:
        raise ValueError("Enter a review with text.")
    probabilities = dict(zip(pipeline.classes_, pipeline.predict_proba([text])[0]))
    if probabilities.keys() != {0, 1}:
        raise ValueError("Expected a binary sentiment checkpoint with labels 0 and 1.")
    prob = [probabilities[0], probabilities[1]]
    pred_idx = int(np.argmax(prob))
    label_name = "Positive" if pred_idx == 1 else "Negative"
    confidence = float(prob[pred_idx])

    return {
        "model": "TF-IDF + Logistic Regression",
        "label": label_name,
        "label_id": pred_idx,
        "confidence": confidence,
        "prob_negative": float(prob[0]),
        "prob_positive": float(prob[1])
    }

def load_bert(model_path=None):
    global _BERT_CACHE
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    import torch

    path = Path(model_path or BERT_BEST_MODEL_DIR).resolve()
    with _BERT_LOCK:
        if _BERT_CACHE is None or _BERT_CACHE[0] != path:
            if not path.is_dir():
                raise FileNotFoundError("Local BERT checkpoint is missing.")
            device = "cuda" if torch.cuda.is_available() else "cpu"
            tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
            model = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True)
            if model.config.num_labels != 2:
                raise OSError("Local BERT checkpoint is not a binary sentiment classifier.")
            model.to(device)
            model.eval()
            _BERT_CACHE = (path, (tokenizer, model, device))
        return _BERT_CACHE[1]


def predict_bert(text: str, model_path=None):
    """
    Dự đoán cảm xúc bằng mô hình BERT đã fine-tune.
    Trả về nhãn, độ tin cậy, phân bố xác suất và danh sách các tokens WordPiece.
    """
    import torch
    text = clean_text_minimal(text)
    if not text:
        raise ValueError("Enter a review with text.")
    tokenizer, model, device = load_bert(model_path)

    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=MAX_LENGTH)
    token_strings = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])

    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.inference_mode():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

    pred_idx = int(np.argmax(probs))
    label_name = "Positive" if pred_idx == 1 else "Negative"
    confidence = float(probs[pred_idx])

    return {
        "model": f"BERT ({MODEL_NAME})",
        "label": label_name,
        "label_id": pred_idx,
        "confidence": confidence,
        "prob_negative": float(probs[0]),
        "prob_positive": float(probs[1]),
        "tokens": token_strings
    }

if __name__ == "__main__":
    sample_text = "The room was a bit small, but the staff was exceptionally helpful and the breakfast was delicious!"
    print(f"[*] Input text: '{sample_text}'\n")

    # Thử nghiệm Baseline
    try:
        res_base = predict_baseline(sample_text)
        print("[+] Kết quả Baseline:")
        print(f"    - Label: {res_base['label']} ({res_base['confidence']*100:.2f}%)")
        print(f"    - Probabilities: [Neg: {res_base['prob_negative']:.4f}, Pos: {res_base['prob_positive']:.4f}]")
    except Exception as e:
        print(f"[-] Lỗi Baseline: {e}")

    # Thử nghiệm BERT
    try:
        res_bert = predict_bert(sample_text)
        print("\n[+] Kết quả BERT:")
        print(f"    - Label: {res_bert['label']} ({res_bert['confidence']*100:.2f}%)")
        print(f"    - Probabilities: [Neg: {res_bert['prob_negative']:.4f}, Pos: {res_bert['prob_positive']:.4f}]")
        print(f"    - WordPiece Tokens: {res_bert['tokens'][:15]}...")
    except Exception as e:
        print(f"[-] Lỗi BERT (có thể chưa hoàn tất huấn luyện): {e}")
