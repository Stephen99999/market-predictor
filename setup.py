from transformers import AutoTokenizer, AutoModelForSequenceClassification
import os

model_name = "ProsusAI/finbert"

print(f"--- Checking files for {model_name} ---")

try:
    # 1. Download/Cache the Tokenizer (Vocab & Config)
    print("Fetching Tokenizer (vocab.txt, config.json)...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    print("✅ Tokenizer cached.")

    # 2. Download/Cache the Model Weights
    # We use use_safetensors=False to match your code configuration
    print("Fetching Model Weights (pytorch_model.bin)...")
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        use_safetensors=False
    )
    print("✅ Model weights cached.")

    print("\nSUCCESS: All files are ready.")
    print("You can now run 'python train_supervised.py' safely.")

except Exception as e:
    print(f"\n❌ Error downloading: {e}")
    print("Tip: If this keeps timing out, try connecting to a different network or VPN.")