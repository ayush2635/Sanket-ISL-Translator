import os
from transformers import AutoTokenizer, AutoModel, T5ForConditionalGeneration

def download_required_models():
    """
    Downloads the necessary model weights from Hugging Face and saves them 
    into the local /demo/cache directory for offline use.
    """
    # 1. Define paths
    base_path = os.path.dirname(os.path.abspath(__file__))
    cache_dir = os.path.join(base_path, 'cache')
    
    # Ensure directories exist
    t5_path = os.path.join(cache_dir, 't5-base')
    timesformer_path = os.path.join(cache_dir, 'timesformer')
    
    os.makedirs(t5_path, exist_ok=True)
    os.makedirs(timesformer_path, exist_ok=True)

    print("🚀 Starting Model Setup for GMT-Former...")

    # 2. Download T5-Base (Tokenizer and Weights)
    print("\n[*] Downloading T5-Base (approx 890MB)...")
    t5_tokenizer = AutoTokenizer.from_pretrained("t5-base")
    t5_model = T5ForConditionalGeneration.from_pretrained("t5-base")
    
    t5_tokenizer.save_pretrained(t5_path)
    t5_model.save_pretrained(t5_path)
    print(f"✅ T5-Base saved to {t5_path}")

    # 3. Download TimeSformer (Kinetics-400 pretrained)
    print("\n[*] Downloading TimeSformer Base (approx 480MB)...")
    # This matches the standard base model used in GMT-Former's vision stream
    ts_model = AutoModel.from_pretrained("facebook/timesformer-base-finetuned-k400")
    
    ts_model.save_pretrained(timesformer_path)
    print(f"✅ TimeSformer saved to {timesformer_path}")

    print("\n✨ Setup Complete! The /cache/ folder is now populated.")

if __name__ == "__main__":
    download_required_models()
