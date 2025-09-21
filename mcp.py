import os
import json
from sentence_transformers import SentenceTransformer
import torch

CACHE_DIR = os.getenv("CACHE_DIR", "./models")
DOMAIN_MODELS = json.loads(os.getenv("DOMAIN_MODELS", '{"general": "sentence-transformers/all-MiniLM-L6-v2", "legal": "nlpaueb/legal-bert-base-uncased"}'))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Cache for loaded models
_models = {}

def get_model_for_domain(domain: str):
    if domain not in _models:
        model_name = DOMAIN_MODELS.get(domain, DOMAIN_MODELS["general"])
        print(f"Loading model for {domain}: {model_name} on {DEVICE}")
        _models[domain] = SentenceTransformer(model_name, cache_folder=CACHE_DIR).to(DEVICE)
        # Verify embedding dimension
        test_embedding = _models[domain].encode(["test"], convert_to_tensor=False)[0]
        print(f"Embedding dimension for {domain}: {len(test_embedding)}")
    return _models[domain]

def load_hf_model(domain: str):
    """Load model for domain (used by app.py)."""
    get_model_for_domain(domain)

def encode_texts(domain: str, texts: list):
    model = get_model_for_domain(domain)
    embeddings = model.encode(texts, convert_to_tensor=False).tolist()
    print(f"Encoded {len(texts)} texts for {domain}, dim={len(embeddings[0])}")
    return embeddings

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", default="general")
    args = parser.parse_args()
    load_hf_model(args.domain)