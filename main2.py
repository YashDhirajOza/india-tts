import os

# 1. Keep downloaded models in hf_cache next to this script
os.environ["HF_HOME"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hf_cache")

# 2. If the model asks for a login, set the HF_TOKEN environment variable.
#    Never write the token in this file.

import torch
from parler_tts import ParlerTTSForConditionalGeneration
from transformers import AutoTokenizer
import soundfile as sf

# 3. Setup device
device = "cuda:0" if torch.cuda.is_available() else "cpu"

# 4. Load the model and tokenizers
print("Loading Indic-Parler model and tokenizers...")
model_id = "ai4bharat/indic-parler-tts"
model = ParlerTTSForConditionalGeneration.from_pretrained(model_id, low_cpu_mem_usage=True).to(device)

# Tokenizer for the spoken text
tokenizer = AutoTokenizer.from_pretrained(model_id)
# Tokenizer for the English description prompt
description_tokenizer = AutoTokenizer.from_pretrained(model.config.text_encoder._name_or_path)

# 5. Define the text and the voice description
text = "नमस्ते! संगीत की तरह जीवन भी खूबसूरत होता है, बस इसे सही ताल में जीना आना चाहिए."
description = "Aditi speaks with a slightly higher pitch in a close-sounding environment. Her voice is clear, with subtle emotional depth and a normal pace, all captured in high-quality recording."

print("Generating expressive audio...")
description_inputs = description_tokenizer(description, return_tensors="pt").to(device)
prompt_inputs = tokenizer(text, return_tensors="pt").to(device)

# 6. Generate the audio array
generation = model.generate(
    input_ids=description_inputs.input_ids,
    attention_mask=description_inputs.attention_mask,
    prompt_input_ids=prompt_inputs.input_ids,
    prompt_attention_mask=prompt_inputs.attention_mask
)

# 7. Extract the array and save the file
audio_arr = generation.cpu().numpy().squeeze()
output_path = "parler_hindi_aditi.wav"
sf.write(output_path, audio_arr, model.config.sampling_rate)

print(f"Done! Audio saved to {output_path}")
