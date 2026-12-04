"""
train_bert.py - Huấn luyện và tinh chỉnh (Fine-tuning) mô hình BERT cho bài toán phân loại cảm xúc.
Mô hình nền tảng: google-bert/bert-base-uncased (110M tham số).
Sử dụng cấu hình tập trung từ src/config.py:
- Đồng bộ Tokenizer và Model uncased.
- Cập nhật trọng số toàn bộ các tầng Encoder (True Fine-Tuning).
- Sử dụng bộ tối ưu AdamW với weight decay và learning rate chuẩn.
- Huấn luyện có kiểm soát, lưu và phục hồi checkpoint tốt nhất.
"""

import os
import sys
import time
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Đảm bảo repository root luôn có trong sys.path khi chạy trực tiếp hoặc dạng module
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import inspect
import torch
from torch.utils.data import Dataset
from transformers.trainer_utils import enable_full_determinism
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    TrainerCallback
)
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# Import cấu hình tập trung
from src.config import (
    require_experiment_dir,
    BERT_BASE_MODEL_PATH,
    MODEL_NAME,
    MAX_LENGTH,
    RANDOM_SEED,
    BATCH_SIZE,
    LEARNING_RATE,
    WEIGHT_DECAY,
    NUM_EPOCHS,
    WARMUP_RATIO,
    BERT_BEST_MODEL_DIR,
    BERT_CHECKPOINTS_DIR,
    FIGURES_DIR,
    BERT_TRAINING_HISTORY_PATH,
    BERT_VAL_METRICS_PATH,
    BERT_VAL_CM_PATH,
    BERT_COMPLETION_MANIFEST_PATH,
    check_bert_model_completeness
)
from src.data import load_and_validate_data, get_train_val_split

class HotelReviewDataset(Dataset):
    """Dataset PyTorch thuần túy cho bài toán phân loại đánh giá khách sạn"""
    def __init__(self, texts, labels, tokenizer, max_length=MAX_LENGTH):
        self.texts = list(texts)
        self.labels = list(labels)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = int(self.labels[idx])
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt"
        )
        item = {key: val.squeeze(0) for key, val in encoding.items()}
        item["labels"] = torch.tensor(label, dtype=torch.long)
        return item

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    acc = accuracy_score(labels, preds)
    prec = precision_score(labels, preds, average="macro", zero_division=0)
    rec = recall_score(labels, preds, average="macro", zero_division=0)
    f1 = f1_score(labels, preds, average="macro", zero_division=0)
    return {
        "accuracy": acc,
        "macro_precision": prec,
        "macro_recall": rec,
        "macro_f1": f1
    }

class LossHistoryCallback(TrainerCallback):
    """Callback để ghi nhận loss và metrics qua từng epoch"""
    def __init__(self):
        self.history = []

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if metrics:
            self.history.append({
                "epoch": state.epoch,
                "step": state.global_step,
                **metrics
            })

def train_bert(epochs=NUM_EPOCHS, batch_size=BATCH_SIZE, lr=LEARNING_RATE, max_length=MAX_LENGTH, seed=RANDOM_SEED):
    require_experiment_dir()
    print("="*65)
    print(f"BẮT ĐẦU FINE-TUNING BERT: {MODEL_NAME}")
    print("="*65)

    enable_full_determinism(seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[*] Thiết bị tính toán: {device}")
    if device == "cuda":
        print(f"[*] Tên GPU: {torch.cuda.get_device_name(0)}")
        print(f"[*] Bộ nhớ VRAM: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")

    # 1. Nạp dữ liệu (Giai đoạn huấn luyện chỉ sử dụng Train và Validation; Test set chỉ nạp ở evaluate.py)
    df = load_and_validate_data()
    train_df, val_df = get_train_val_split(df, random_state=seed)

    # 2. Tokenizer
    print(f"\n[*] Đang khởi tạo Tokenizer: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(BERT_BASE_MODEL_PATH or MODEL_NAME)

    print(f"[*] Đang khởi tạo PyTorch Dataset (max_length={max_length})...")
    train_ds = HotelReviewDataset(train_df["text"], train_df["label"], tokenizer, max_length=max_length)
    val_ds = HotelReviewDataset(val_df["text"], val_df["label"], tokenizer, max_length=max_length)

    # 3. Khởi tạo Mô hình
    print(f"[*] Đang tải mô hình tiền huấn luyện: {MODEL_NAME}")
    model = AutoModelForSequenceClassification.from_pretrained(
        BERT_BASE_MODEL_PATH or MODEL_NAME, num_labels=2
    )
    model.to(device)

    # Thư mục lưu checkpoint và artifacts (LƯU Ý: Không tạo trước BERT_BEST_MODEL_DIR để đảm bảo nguyên tắc artifact guard)
    os.makedirs(BERT_CHECKPOINTS_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(BERT_TRAINING_HISTORY_PATH), exist_ok=True)

    # 4. Cấu hình TrainingArguments
    total_train_steps = int(np.ceil(len(train_ds) / batch_size) * epochs)
    warmup_steps = int(total_train_steps * WARMUP_RATIO)

    training_args_params = inspect.signature(TrainingArguments.__init__).parameters
    training_args_kwargs = {
        "output_dir": BERT_CHECKPOINTS_DIR,
        "eval_strategy": "epoch",
        "save_strategy": "epoch",
        "learning_rate": lr,
        "per_device_train_batch_size": batch_size,
        "per_device_eval_batch_size": batch_size * 2,
        "num_train_epochs": epochs,
        "weight_decay": WEIGHT_DECAY,
        "fp16": (device == "cuda"),
        "load_best_model_at_end": True,
        "metric_for_best_model": "macro_f1",
        "greater_is_better": True,
        "logging_strategy": "steps",
        "logging_steps": 50,
        "save_total_limit": 2,
        "seed": seed,
        "full_determinism": True,
        "report_to": "none"
    }
    if "warmup_ratio" in training_args_params:
        training_args_kwargs["warmup_ratio"] = WARMUP_RATIO
    else:
        training_args_kwargs["warmup_steps"] = warmup_steps

    training_args = TrainingArguments(**training_args_kwargs)

    history_cb = LossHistoryCallback()

    # Tương thích với API Hugging Face Transformers mới (processing_class thay cho tokenizer)
    trainer_init_params = inspect.signature(Trainer.__init__).parameters
    trainer_kwargs = {
        "model": model,
        "args": training_args,
        "train_dataset": train_ds,
        "eval_dataset": val_ds,
        "compute_metrics": compute_metrics,
        "callbacks": [history_cb]
    }
    if "processing_class" in trainer_init_params:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = Trainer(**trainer_kwargs)

    # 5. Huấn luyện
    print("\n[*] Bắt đầu quá trình huấn luyện (Fine-Tuning)...")
    start_time = time.perf_counter()
    train_result = trainer.train()
    training_time = time.perf_counter() - start_time
    print(f"\n[+] Quá trình huấn luyện hoàn tất sau {training_time:.2f} giây ({training_time/60:.2f} phút).")

    # 6. Lưu best model & tokenizer
    print(f"[*] Đang lưu mô hình tốt nhất về: {BERT_BEST_MODEL_DIR}")
    trainer.save_model(BERT_BEST_MODEL_DIR)
    tokenizer.save_pretrained(BERT_BEST_MODEL_DIR)
    print("[+] Mô hình và Tokenizer đã được lưu thành công.")

    # 7. Đánh giá mô hình tốt nhất trên tập Validation độc lập (Development Evaluation)
    print("\n[*] Đang đánh giá checkpoint tốt nhất trên tập Validation...")
    val_eval_start = time.perf_counter()
    val_predict_output = trainer.predict(val_ds)
    val_inference_time = time.perf_counter() - val_eval_start

    val_logits = val_predict_output.predictions
    val_preds = np.argmax(val_logits, axis=1)
    val_labels = val_predict_output.label_ids

    val_acc = accuracy_score(val_labels, val_preds)
    val_prec_macro = precision_score(val_labels, val_preds, average="macro", zero_division=0)
    val_rec_macro = recall_score(val_labels, val_preds, average="macro", zero_division=0)
    val_f1_macro = f1_score(val_labels, val_preds, average="macro", zero_division=0)
    val_f1_weighted = f1_score(val_labels, val_preds, average="weighted", zero_division=0)

    val_prec_per_class = precision_score(val_labels, val_preds, average=None, zero_division=0)
    val_rec_per_class = recall_score(val_labels, val_preds, average=None, zero_division=0)
    val_f1_per_class = f1_score(val_labels, val_preds, average=None, zero_division=0)
    val_cm = confusion_matrix(val_labels, val_preds)

    assert val_cm.sum() == len(val_ds), f"Ma trận nhầm lẫn có tổng ({val_cm.sum()}) khác số mẫu validation ({len(val_ds)})"

    print(f"BERT Val Accuracy:        {val_acc*100:.2f}%")
    print(f"BERT Val Macro Precision: {val_prec_macro:.4f}")
    print(f"BERT Val Macro Recall:    {val_rec_macro:.4f}")
    print(f"BERT Val Macro F1:        {val_f1_macro:.4f}")
    print(f"BERT Val Weighted F1:     {val_f1_weighted:.4f}")
    print(f"BERT Val Inference Time:  {val_inference_time:.3f}s")
    print(f"BERT Val Confusion Matrix:\n{val_cm}")

    peak_allocated_gb = float(torch.cuda.max_memory_allocated() / (1024**3)) if device == "cuda" else None
    peak_reserved_gb = float(torch.cuda.max_memory_reserved() / (1024**3)) if device == "cuda" else None
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "N/A"

    # Lưu metrics validation
    os.makedirs(os.path.dirname(BERT_VAL_METRICS_PATH), exist_ok=True)
    bert_val_metrics = {
        "model_name": MODEL_NAME,
        "evaluation_split": "validation",
        "sample_count": len(val_ds),
        "accuracy": float(val_acc),
        "macro_precision": float(val_prec_macro),
        "macro_recall": float(val_rec_macro),
        "macro_f1": float(val_f1_macro),
        "weighted_f1": float(val_f1_weighted),
        "class_0_precision": float(val_prec_per_class[0]),
        "class_0_recall": float(val_rec_per_class[0]),
        "class_0_f1": float(val_f1_per_class[0]),
        "class_1_precision": float(val_prec_per_class[1]),
        "class_1_recall": float(val_rec_per_class[1]),
        "class_1_f1": float(val_f1_per_class[1]),
        "inference_time_seconds": float(val_inference_time),
        "confusion_matrix": val_cm.tolist(),
        "best_checkpoint": str(trainer.state.best_model_checkpoint),
        "best_metric": float(trainer.state.best_metric) if trainer.state.best_metric is not None else None,
        "metric_for_best_model": "macro_f1",
        "training_configuration": {
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": lr,
            "max_length": max_length,
            "weight_decay": WEIGHT_DECAY,
            "warmup_ratio": WARMUP_RATIO,
            "warmup_steps": warmup_steps,
            "seed": seed,
            "fp16": (device == "cuda")
        },
        "training_time_seconds": float(training_time),
        "device": device,
        "gpu_name": gpu_name,
        "peak_vram_allocated_gb": peak_allocated_gb,
        "peak_vram_reserved_gb": peak_reserved_gb
    }

    with open(BERT_VAL_METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(bert_val_metrics, f, indent=4, ensure_ascii=False)
    print(f"[+] Đã lưu BERT validation metrics tại: {BERT_VAL_METRICS_PATH}")

    # Lưu confusion matrix figure
    plt.figure(figsize=(6, 5))
    sns.heatmap(val_cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["Negative (0)", "Positive (1)"],
                yticklabels=["Negative (0)", "Positive (1)"],
                annot_kws={"size": 14, "weight": "bold"})
    plt.title("BERT Validation Confusion Matrix", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Predicted Label", fontsize=11)
    plt.ylabel("True Label", fontsize=11)
    plt.tight_layout()
    plt.savefig(BERT_VAL_CM_PATH, dpi=300)
    plt.close()
    print(f"[+] Đã lưu BERT validation confusion matrix tại: {BERT_VAL_CM_PATH}")

    # 8. Trích xuất lịch sử huấn luyện chi tiết từ trainer.state.log_history (bao gồm cả Train Loss và Val Loss)
    train_loss_points = []
    eval_points = []
    for entry in trainer.state.log_history:
        if "loss" in entry and "epoch" in entry:
            train_loss_points.append({
                "epoch": entry["epoch"],
                "step": entry["step"],
                "train_loss": entry["loss"]
            })
        if "eval_loss" in entry and "epoch" in entry:
            eval_points.append({
                "epoch": entry["epoch"],
                "step": entry["step"],
                "eval_loss": entry["eval_loss"],
                "eval_accuracy": entry.get("eval_accuracy", 0.0),
                "eval_macro_f1": entry.get("eval_macro_f1", 0.0)
            })

    history_payload = {
        "model_name": MODEL_NAME,
        "training_time_seconds": training_time,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": lr,
        "max_length": max_length,
        "train_loss_history": train_loss_points,
        "eval_history": eval_points,
        "callback_history": history_cb.history,
        "train_runtime": train_result.metrics.get("train_runtime", training_time),
        "final_train_loss": train_result.metrics.get("train_loss", 0.0)
    }

    with open(BERT_TRAINING_HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(history_payload, f, indent=4, ensure_ascii=False)
    print(f"[+] Đã lưu lịch sử huấn luyện tại: {BERT_TRAINING_HISTORY_PATH}")

    # 9. Vẽ đồ thị Train Loss, Validation Loss & Validation Metrics qua các Epoch
    if len(eval_points) > 0:
        val_epochs = [h["epoch"] for h in eval_points]
        val_losses = [h["eval_loss"] for h in eval_points]
        val_accs = [h["eval_accuracy"] for h in eval_points]
        val_f1s = [h["eval_macro_f1"] for h in eval_points]

        plt.figure(figsize=(11, 4.5))

        # Subplot 1: Loss curves (Train Loss + Validation Loss)
        plt.subplot(1, 2, 1)
        if len(train_loss_points) > 0:
            tr_epochs = [h["epoch"] for h in train_loss_points]
            tr_losses = [h["train_loss"] for h in train_loss_points]
            plt.plot(tr_epochs, tr_losses, color="#3498db", alpha=0.6, linewidth=1.5, label="Train Loss (Step)")
        plt.plot(val_epochs, val_losses, marker="o", color="#e74c3c", linewidth=2, label="Validation Loss")
        plt.title("Training & Validation Loss across Epochs", fontsize=12, fontweight="bold")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.legend()

        # Subplot 2: Validation Metrics (Accuracy & Macro F1)
        plt.subplot(1, 2, 2)
        plt.plot(val_epochs, val_accs, marker="s", color="#2ecc71", linewidth=2, label="Val Accuracy")
        plt.plot(val_epochs, val_f1s, marker="^", color="#9b59b6", linewidth=2, label="Val Macro F1")
        plt.title("Validation Accuracy & Macro F1 across Epochs", fontsize=12, fontweight="bold")
        plt.xlabel("Epoch")
        plt.ylabel("Score")
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.legend()

        plt.tight_layout()
        curve_path = os.path.join(FIGURES_DIR, "training_history.png")
        plt.savefig(curve_path, dpi=300)
        plt.close()
        print(f"[+] Đã lưu đồ thị quá trình huấn luyện tại: {curve_path}")

    # 10. Ghi Manifest hoàn thành và kiểm tra artifact guard
    manifest_data = {
        "model_name": MODEL_NAME,
        "completion_timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "training_time_seconds": float(training_time),
        "best_checkpoint": str(trainer.state.best_model_checkpoint),
        "best_validation_macro_f1": float(val_f1_macro),
        "validation_accuracy": float(val_acc),
        "status": "COMPLETED",
        "files_verified": [
            f for f in os.listdir(BERT_BEST_MODEL_DIR) if os.path.isfile(os.path.join(BERT_BEST_MODEL_DIR, f))
        ]
    }
    with open(BERT_COMPLETION_MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest_data, f, indent=4, ensure_ascii=False)
    print(f"[+] Đã lưu completion manifest tại: {BERT_COMPLETION_MANIFEST_PATH}")

    # Kiểm tra tính toàn vẹn thông qua hàm dùng chung
    completeness_issues = check_bert_model_completeness(BERT_BEST_MODEL_DIR)
    if completeness_issues:
        raise RuntimeError(f"Lỗi kiểm tra tính hoàn thiện của mô hình BERT: {completeness_issues}")
    print("[+] Kiểm tra tính hoàn thiện artifact mô hình BERT: 100% HỢP LỆ")

    return BERT_BEST_MODEL_DIR

if __name__ == "__main__":
    train_bert()
