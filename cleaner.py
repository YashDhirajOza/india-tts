import os
import torch
from transformers import AutoTokenizer
from parler_tts import ParlerTTSForConditionalGeneration

# Cache folder next to this script
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hf_cache")
device = "cuda:0" if torch.cuda.is_available() else "cpu"

# Load models into the specified D: drive directory
model_id = "ai4bharat/indic-parler-tts"

model = ParlerTTSForConditionalGeneration.from_pretrained(
    model_id,
    cache_dir=CACHE_DIR
).to(device)

tokenizer = AutoTokenizer.from_pretrained(
    model_id,
    cache_dir=CACHE_DIR
)
