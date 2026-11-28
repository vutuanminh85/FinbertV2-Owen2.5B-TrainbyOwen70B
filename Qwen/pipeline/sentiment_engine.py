import os
import sys
import re
import json
import time
from pathlib import Path
from typing import List, Dict, Any

# Ensure stdout handles UTF-8 on Windows
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

def _init_llama_dlls():
    """Ensure Windows loads llama.dll and its dependencies properly."""
    if sys.platform == "win32":
        venv_dir = Path(__file__).resolve().parent.parent.parent / "venv"
        llama_lib = venv_dir / "Lib" / "site-packages" / "llama_cpp" / "lib"
        torch_lib = venv_dir / "Lib" / "site-packages" / "torch" / "lib"

        if llama_lib.exists():
            try:
                os.add_dll_directory(str(llama_lib))
            except Exception:
                pass
        if torch_lib.exists():
            try:
                os.add_dll_directory(str(torch_lib))
            except Exception:
                pass

        # Preload base ggml dlls so Windows dlopen finds them
        import ctypes
        for base_dll in ["ggml-base.dll", "ggml.dll"]:
            dll_p = llama_lib / base_dll
            if dll_p.exists():
                try:
                    ctypes.CDLL(str(dll_p))
                except Exception:
                    pass

_init_llama_dlls()


class QwenSentimentEngine:
    """
    Financial Sentiment Engine powered by fine-tuned SLM Qwen 2.5 (3B Instruct).
    Performs dual-role evaluation:
      1. Quantitative scoring [-1.0 to 1.0] and sentiment classification.
      2. Concise qualitative commentary (nhận xét ngắn dưới 15 từ).
    """

    _instance = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super(QwenSentimentEngine, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self, model_path: str = None, n_gpu_layers: int = -1, n_ctx: int = 2048):
        if getattr(self, "_initialized", False):
            return

        if model_path is None:
            # Default to the fine-tuned GGUF inside the Qwen directory
            base_dir = Path(__file__).resolve().parent.parent
            model_path = str(base_dir / "Qwen2.5-3B-Instruct.Q4_K_M.gguf")

        self.model_path = model_path
        self.n_gpu_layers = n_gpu_layers
        self.n_ctx = n_ctx
        self.llm = None
        self._load_model()
        self._initialized = True

    def _load_model(self):
        """Loads GGUF model via llama_cpp with GPU offload, with fallback if needed."""
        print(f"[QwenEngine] Initializing Qwen SLM from: {self.model_path}")
        t0 = time.time()

        if Path(self.model_path).exists():
            try:
                from llama_cpp import Llama
                self.llm = Llama(
                    model_path=self.model_path,
                    n_gpu_layers=self.n_gpu_layers,
                    n_ctx=self.n_ctx,
                    verbose=False
                )
                print(f"[QwenEngine] Loaded GGUF model onto GPU in {time.time()-t0:.2f}s")
                return
            except Exception as e:
                print(f"[QwenEngine] llama_cpp loader warning: {e}. Trying fallback...")

        # Fallback to HuggingFace Transformers if GGUF fails
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
            hf_id = "Qwen/Qwen2.5-3B-Instruct"
            print(f"[QwenEngine] Loading HF fallback: {hf_id}")
            self.tokenizer = AutoTokenizer.from_pretrained(hf_id)
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16
            )
            self.hf_model = AutoModelForCausalLM.from_pretrained(
                hf_id,
                quantization_config=bnb_config,
                device_map="auto"
            )
            self.llm = "hf"
            print(f"[QwenEngine] Loaded HF model in {time.time()-t0:.2f}s")
        except Exception as e:
            raise RuntimeError(f"Failed to load Qwen engine via GGUF and HF: {e}")

    def _generate(self, prompt: str, max_tokens: int = 150) -> str:
        """Raw generation wrapper."""
        if hasattr(self, "llm") and self.llm != "hf" and self.llm is not None:
            out = self.llm(
                prompt,
                max_tokens=max_tokens,
                temperature=0.1,
                top_p=0.9,
                stop=["<|im_end|>", "```\n\n"]
            )
            return out["choices"][0]["text"].strip()
        else:
            # HF fallback
            import torch
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.hf_model.device)
            with torch.no_grad():
                outputs = self.hf_model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    temperature=0.1,
                    top_p=0.9,
                    do_sample=False
                )
            generated_ids = outputs[0][inputs.input_ids.shape[1]:]
            return self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

    def _parse_response(self, text: str) -> Dict[str, Any]:
        """Parses model response into a structured dict with score, sentiment, confidence, comment."""
        # Strip potential markdown formatting
        cleaned = text.strip()
        if cleaned.startswith("```json"):
            cleaned = cleaned[7:]
        elif cleaned.startswith("```"):
            cleaned = cleaned[3:]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        cleaned = cleaned.strip()

        # Try JSON parse
        try:
            data = json.loads(cleaned)
            score = float(data.get("score", 0.0))
            sentiment = str(data.get("sentiment", "neutral")).lower()
            confidence = float(data.get("confidence", 0.8))
            comment = str(data.get("nhan_xet_ngan", "")).strip()
        except Exception:
            # Fallback regex extraction
            score_match = re.search(r'"score"\s*:\s*([-+]?\d*\.?\d+)', text)
            sentiment_match = re.search(r'"sentiment"\s*:\s*"([^"]+)"', text, re.IGNORECASE)
            conf_match = re.search(r'"confidence"\s*:\s*([-+]?\d*\.?\d+)', text)
            comment_match = re.search(r'"nhan_xet_ngan"\s*:\s*"([^"]+)"', text)

            score = float(score_match.group(1)) if score_match else 0.0
            sentiment = sentiment_match.group(1).lower() if sentiment_match else "neutral"
            confidence = float(conf_match.group(1)) if conf_match else 0.75
            comment = comment_match.group(1) if comment_match else "Thông tin tài chính ổn định."

        # Bound score to [-1.0, 1.0]
        score = max(-1.0, min(1.0, score))
        if score >= 0.2:
            sentiment = "positive"
        elif score <= -0.2:
            sentiment = "negative"
        elif abs(score) < 0.2 and sentiment not in ["positive", "negative", "neutral"]:
            sentiment = "neutral"

        # Construct probabilities distribution compatible with SentimentGauge formulas
        # (Topic 1 - SLM.pdf Section 5)
        if sentiment == "positive":
            p_pos = min(0.96, max(0.55, (score + 1.0) / 2.0))
            p_neg = max(0.02, round((1.0 - p_pos) * 0.35, 4))
            p_neu = round(1.0 - p_pos - p_neg, 4)
        elif sentiment == "negative":
            p_neg = min(0.96, max(0.55, (abs(score) + 1.0) / 2.0))
            p_pos = max(0.02, round((1.0 - p_neg) * 0.35, 4))
            p_neu = round(1.0 - p_neg - p_pos, 4)
        else:
            p_neu = min(0.90, max(0.60, confidence))
            remainder = 1.0 - p_neu
            p_pos = round(remainder / 2.0, 4)
            p_neg = round(remainder / 2.0, 4)

        return {
            "score": round(score, 4),
            "sentiment": sentiment,
            "confidence": round(confidence, 4),
            "probabilities": {
                "positive": round(p_pos, 4),
                "negative": round(p_neg, 4),
                "neutral": round(p_neu, 4)
            },
            "nhan_xet_ngan": comment
        }

    def analyze_headline(self, headline_text: str) -> Dict[str, Any]:
        """
        Analyzes a single news headline with Qwen 2.5 SLM.
        Returns:
          - score: [-1.0 to 1.0]
          - prediction: 'positive' | 'negative' | 'neutral'
          - confidence: float
          - probabilities: {positive, negative, neutral}
          - nhan_xet_ngan: Vietnamese concise summary comment
        """
        prompt = (
            "<|im_start|>system\n"
            "Bạn là trợ lý phân tích tài chính AI. Hãy đánh giá cảm xúc tiêu đề tin tức tài chính sau.\n"
            "Chỉ trả về JSON thuần túy, không kèm bất kỳ giải thích nào ngoài JSON:\n"
            "{\n"
            '  "score": <số thực từ -1.0 đến 1.0>,\n'
            '  "sentiment": "positive" | "negative" | "neutral",\n'
            '  "confidence": <số thực từ 0.0 đến 1.0>,\n'
            '  "nhan_xet_ngan": "<nhận xét ngắn dưới 15 từ bằng tiếng Việt về tác động tới cổ phiếu hoặc thị trường>"\n'
            "}<|im_end|>\n"
            f"<|im_start|>user\nTiêu đề: {headline_text}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )

        res = self._generate(prompt)
        parsed = self._parse_response(res)
        return {
            "title": headline_text,
            "prediction": parsed["sentiment"],
            "score": parsed["score"],
            "confidence": parsed["confidence"],
            "probabilities": parsed["probabilities"],
            "nhan_xet_ngan": parsed["nhan_xet_ngan"]
        }

    def analyze_batch(self, headlines: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Batch inference for list of headline objects (from NewsAggregator).
        """
        results = []
        for item in headlines:
            title = item.get("title", "")
            if not title:
                continue
            analysis = self.analyze_headline(title)
            # Combine original metadata (source, category, symbol) with model output
            combined = {
                "title": title,
                "source": item.get("source", "Financial News"),
                "category": item.get("category", "general"),
                "symbol": item.get("symbol", ""),
                "prediction": analysis["prediction"],
                "score": analysis["score"],
                "confidence": analysis["confidence"],
                "probabilities": analysis["probabilities"],
                "nhan_xet_ngan": analysis["nhan_xet_ngan"]
            }
            results.append(combined)
        return results
