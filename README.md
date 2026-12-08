# GTA 6 AI Clipper (Cloud Kaggle T4 x2 & Local)

Recorded stream / YouTube VOD se automatic 9:16 vertical Shorts banata hai — bina OBS ke!

## Features
- **No OBS Needed:** Audio shout spikes + YouTube chat replay se best moments detect karta hai.
- **Visual Facecam GUI:** Frame preview par 2 click karke apna facecam box select karo. Gameplay half mein facecam kabhi nahi dikhega.
- **Custom Watermark (Optional):** By default koi watermark nahi hai; GUI ya `config.toml` mein apna `@handle` daal sakte ho.
- **Whisper + Gemini Audio:** `faster-whisper` (`large-v3` on Kaggle T4 GPU) + Gemini Flash (audio sun kar Roman Hinglish captions, game characters ki lines drop, title, hashtags, 1–10 score).
- **Review & Export:** Har clip play karo, captions edit karo, look badlo, re-render karo, ZIP download karo ya YouTube par PRIVATE upload karo.

## Quick Start (Kaggle T4 x2)
1. Kaggle Notebook mein **GPU T4 x2** aur **Internet ON** karo.
2. **Add-ons -> Secrets** mein `GEMINI_API_KEY` add karo.
3. `kaggle_clipper.ipynb` run karo — `python app.py ui --share` aapko ek public link dega jahan se poora GUI use kar sakte ho.

## Quick Start (Local PC)
```bash
pip install -r requirements.txt
copy .env.example .env   # add GEMINI_API_KEY
python app.py doctor
python app.py ui
```
Open `http://127.0.0.1:8770` in your browser.
