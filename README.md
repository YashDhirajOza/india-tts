# India TTS: Gujarati and Hindi speech from open models

Small tests of open text-to-speech models for Indian languages.

| Script | Model | Language |
|---|---|---|
| `main.py` | [Meta MMS-TTS](https://huggingface.co/facebook/mms-tts-guj), a VITS model | Gujarati |
| `main2.py` | [AI4Bharat Indic Parler-TTS](https://huggingface.co/ai4bharat/indic-parler-tts) | Hindi |
| `wokring_1_hindi_tts.ipynb` | Indic Parler-TTS on Google Colab | Hindi |
| `cleaner.py` | Downloads Indic Parler-TTS into the local `hf_cache` folder | |

The two models work differently. MMS has one fixed voice for each language. Parler takes a second input, a sentence in English that describes the voice:

> Aditi speaks with a slightly higher pitch in a close-sounding environment. Her voice is clear, with subtle emotional depth and a normal pace, all captured in high-quality recording.

## Run it

```bash
pip install -r requirements.txt
python main.py     # writes mms_gujarati_output.wav
python main2.py    # writes parler_hindi_aditi.wav
```

Both scripts use a GPU when there is one. Models go to `hf_cache/`, which git ignores. If Hugging Face asks for a login, set the `HF_TOKEN` environment variable. Do not write the token in the code.

---

By [Yash Oza](https://yash-oza.vercel.app), data science student in Ahmedabad · [more projects](https://github.com/YashDhirajOza)
