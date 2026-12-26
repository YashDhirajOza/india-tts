from transformers import VitsModel, AutoTokenizer
import torch
import soundfile as sf

# 1. Define the model ID (Gujarati in this case)
model_id = "facebook/mms-tts-guj"

print(f"Loading {model_id}...")

# 2. Load the tokenizer and the VITS model
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = VitsModel.from_pretrained(model_id)

# 3. Prepare your text
text = "નમસ્તે! સંગીતની જેમ જીવન પણ સુંદર છે, બસ તેને સાચા તાલમાં જીવતા આવડવું જોઈએ."
print("Generating audio...")

# 4. Tokenize and generate
inputs = tokenizer(text, return_tensors="pt")

with torch.no_grad():
    # The model outputs a dataclass where the audio array is stored in '.waveform'
    output = model(**inputs).waveform

# 5. Extract the array and save it
# The output waveform has a shape of (1, audio_length). We grab the 1D array for saving.
audio_data = output[0].cpu().numpy()
sample_rate = model.config.sampling_rate

output_path = "mms_gujarati_output.wav"
sf.write(output_path, audio_data, samplerate=sample_rate)

print(f"Done! Audio saved to {output_path}")
