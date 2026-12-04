# Research reproduction and model card

## Research inputs

The experiment uses Booking.com's [Accommodation Review Dataset at the pinned revision](https://huggingface.co/datasets/Booking-com/accommodation-reviews/tree/e72374fb655787f842e1479624f8e1ee00b189bd), root file `val.csv`. Review the [publisher's terms and attribution](../THIRD_PARTY_NOTICES.md) first. The recorded experiment was conducted locally in a noncommercial research scope. The input SHA-256 is `c88808570422743a03a066f497b5c33041f7f0d2b45878c8bbd66bfb8947f28b`.

Use the [base BERT checkpoint at its pinned revision](https://huggingface.co/google-bert/bert-base-uncased/tree/86b5e0934494bd15c9632b12f734a8a67f723594). It provides an English uncased WordPiece tokenizer and a Transformer encoder. The trained head produces negative and positive scores. Trust the source of any local checkpoint or serialized baseline you load.

## Procedure

Run these commands from the repository root using an active Python 3.11 environment. Keep corpora and run outputs in private directories and start with a new experiment directory.

```bash
python -m src.prepare_booking_reviews /local/booking-val.csv /local/hotel-research.csv
export BERT_DATA_PATH=/local/hotel-research.csv
export BERT_BASE_MODEL_PATH=/local/bert-base-uncased
export BERT_RUN_DIR=/local/experiment-01
export PYTHONHASHSEED=42 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -m src.data
python -m src.train_baseline
python -m src.train_bert
python -m src.evaluate
```

The preparation command records file hashes and sample counts. Ratings at most 6 and at least 9 become negative and positive proxy labels. The procedure uses at most one review per property, holds out the UK, and assigns other properties to training or validation by seeded hash. It checks group overlap and character-four-gram Jaccard overlap at 0.85. Semantic paraphrases can pass that lexical check.

## Evaluation

The recorded run used Windows, PyTorch 2.14.0+cu130 and an RTX 5050. Training used 840 reviews, validation 212, and test 139. Test confusion matrices use rows for true labels and columns for predictions, with negative first. TF-IDF produced `[[12, 14], [5, 108]]`. BERT produced `[[21, 5], [16, 97]]`. Two deterministic runs matched these matrices and the saved checkpoint bytes on that environment.

The score applies to the selected 2023 reviews in this source. Small negative-class support limits precision, and the benchmark says little about mixed ratings, other platforms, languages or time periods. The generated demo has its own invented data and tiny weights. Its outputs serve only to verify the application and training path.
