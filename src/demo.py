"""Build and verify a tiny BERT checkpoint from invented reviews on the CPU."""

import argparse
import csv
import os
from pathlib import Path
import re


EXAMPLES = {
    0: ("broken shower", "cold breakfast", "dirty carpet", "noisy corridor",
        "stained bedding", "rude reception", "loose handle", "leaking ceiling"),
    1: ("quiet suite", "warm breakfast", "spotless carpet", "helpful staff",
        "fresh bedding", "friendly reception", "comfortable pillow", "bright room"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/runs/demo"))
    args = parser.parse_args()
    root = args.output.resolve()
    repo = Path(__file__).resolve().parent.parent
    if root.is_relative_to(repo) and not root.is_relative_to(repo / "artifacts/runs"):
        parser.error("Use an output outside this repository or under artifacts/runs.")
    if root.exists():
        parser.error("Choose a new output directory.")

    root.mkdir(parents=True)
    base = root / "base"
    csv_path = root / "synthetic.csv"
    rows = [
        (sentence, label)
        for label, phrases in EXAMPLES.items()
        for phrase in phrases
        for sentence in (f"The {phrase} stood out.", f"I remember the {phrase}.", f"We had a {phrase}.")
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("text", "label"))
        writer.writerows(rows)

    os.environ.update(BERT_RUN_DIR=str(root), BERT_DATA_PATH=str(csv_path),
                      BERT_BASE_MODEL_PATH=str(base), HF_HUB_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1", CUDA_VISIBLE_DEVICES="")
    import torch
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizer

    words = sorted(set(re.findall(r"[a-z]+|[.]", " ".join(text.lower() for text, _ in rows))))
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *words]
    tokenizer = BertTokenizer(vocab={word: index for index, word in enumerate(vocab)})
    torch.set_num_threads(2)
    torch.manual_seed(42)
    model = BertForSequenceClassification(BertConfig(
        vocab_size=len(vocab), hidden_size=24, intermediate_size=48,
        num_hidden_layers=1, num_attention_heads=2, num_labels=2,
    ))
    model.save_pretrained(base, safe_serialization=True)
    tokenizer.save_pretrained(base)

    from src.predict import predict_bert
    from src.train_bert import train_bert

    print("Synthetic smoke run. Its scores describe the fixture only.")
    train_bert(epochs=6, batch_size=8, lr=0.003, max_length=32)
    result = predict_bert("The quiet suite stood out.")
    if abs(result["prob_negative"] + result["prob_positive"] - 1) > 1e-5:
        raise RuntimeError("Unexpected output from local inference.")
    print(f"Generated demo checkpoint at {root / 'model/bert_best_model'}")


if __name__ == "__main__":
    main()
