import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from typing import List, Dict, Any, Union

class FinBERTSentimentEngine:
    """
    Local GPU-accelerated Sentiment Inference Engine using ProsusAI/finbert.
    Conforms to parameters from Topic 1 - SLM.pdf Section 5:
    - top_k: 3 (returns all 3 label probabilities)
    - function_to_apply: "softmax" (probabilities sum to 1.0)
    """
    _instance = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super(FinBERTSentimentEngine, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self, model_name: str = "ProsusAI/finbert", device: str = None):
        if getattr(self, "_initialized", False):
            return

        if device is None:
            self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        print(f"[FinBERTSentimentEngine] Initializing on device: {self.device}...")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_name, local_files_only=True).to(self.device)
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device)
        self.model.eval()

        # Labels mapping: {0: 'positive', 1: 'negative', 2: 'neutral'}
        self.id2label = self.model.config.id2label
        self._initialized = True
        print("[FinBERTSentimentEngine] Model loaded successfully.")

    def analyze_batch(self, items: List[Union[str, Dict[str, Any]]], batch_size: int = 16) -> List[Dict[str, Any]]:
        """
        Runs batch inference on a list of headline texts or news dicts.
        """
        if not items:
            return []

        # Extract texts
        texts = [item["title"] if isinstance(item, dict) else str(item) for item in items]
        results = []

        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            batch_items = items[i:i + batch_size]

            inputs = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt"
            ).to(self.device)

            with torch.no_grad():
                outputs = self.model(**inputs)
                # Softmax normalization ensuring probabilities sum to 1.0
                probs = F.softmax(outputs.logits, dim=-1).cpu().numpy()

            for j, p in enumerate(probs):
                pos_prob = float(p[0])
                neg_prob = float(p[1])
                neu_prob = float(p[2])

                pred_idx = int(p.argmax())
                pred_label = self.id2label[pred_idx]
                sentiment_score = pos_prob - neg_prob

                item_info = batch_items[j] if isinstance(batch_items[j], dict) else {"title": batch_items[j]}
                analysis = {
                    **item_info,
                    "prediction": pred_label,
                    "confidence": float(p[pred_idx]),
                    "sentiment_score": round(sentiment_score, 4),
                    "probabilities": {
                        "positive": round(pos_prob, 4),
                        "negative": round(neg_prob, 4),
                        "neutral": round(neu_prob, 4)
                    }
                }
                results.append(analysis)

        return results

