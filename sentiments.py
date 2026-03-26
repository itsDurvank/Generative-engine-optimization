# sentiments.py
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
import torch
import json

class SentimentAnalyzer:
    def __init__(self, model_name: str = "cardiffnlp/twitter-roberta-base-sentiment-latest"):
        """
        High-performance transformer-based sentiment analyzer.
        """
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.device = 0 if torch.cuda.is_available() else -1

        self.analyzer = pipeline(
            "sentiment-analysis",
            model=self.model,
            tokenizer=self.tokenizer,
            device=self.device
        )

    def analyze(self, text: str) -> dict:
        """
        Analyze sentiment and return JSON result.
        """
        if not text or not text.strip():
            return {"error": "Empty text provided."}

        result = self.analyzer(text)[0]

        # Normalize label names
        label_map = {
            "LABEL_0": "negative",
            "LABEL_1": "neutral",
            "LABEL_2": "positive",
            "NEGATIVE": "negative",
            "NEUTRAL": "neutral",
            "POSITIVE": "positive"
        }

        label = label_map.get(result["label"], result["label"].lower())
        confidence = round(float(result["score"]), 3)

        return {
            "text": text,
            "sentiment": label,
            "confidence": confidence
        }


# ✅ Allow this file to be run independently
if __name__ == "__main__":
    analyzer = SentimentAnalyzer()
    print("🧠 Simple Sentiment Analysis Tool")
    print("Type a sentence to analyze its sentiment (or 'exit' to quit).")
    print("-" * 60)

    while True:
        user_input = input("\nEnter text: ").strip()
        if user_input.lower() in ["exit", "quit"]:
            print("👋 Exiting sentiment analyzer.")
            break
        result = analyzer.analyze(user_input)
        print(json.dumps(result, indent=2, ensure_ascii=False))
