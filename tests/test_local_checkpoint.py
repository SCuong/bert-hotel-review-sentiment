import tempfile
import unittest
from pathlib import Path

import torch
from transformers import BertConfig, BertForSequenceClassification, BertTokenizer

from src.predict import predict_bert


class LocalCheckpointTests(unittest.TestCase):
    def test_real_transformer_loading_and_inference_with_synthetic_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            labels = ['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]', 'fictional', 'room']
            tokenizer = BertTokenizer(vocab={word: i for i, word in enumerate(labels)})
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(1)
                model = BertForSequenceClassification(BertConfig(
                    vocab_size=len(labels), hidden_size=8, num_attention_heads=2,
                    intermediate_size=16, num_hidden_layers=1, num_labels=2,
                ))
            tokenizer.save_pretrained(directory)
            model.save_pretrained(directory, safe_serialization=True)
            self.assertTrue((Path(directory) / 'model.safetensors').is_file())
            result = predict_bert('<b>FICTIONAL</b> room', directory)
            self.assertIn('fictional', result['tokens'])
            self.assertAlmostEqual(
                result['prob_negative'] + result['prob_positive'],
                1.0,
                delta=2 * torch.finfo(torch.float32).eps,
            )
            self.assertEqual(result['confidence'], max(result['prob_negative'], result['prob_positive']))
