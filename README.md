# K-E-N Entertainment Center — Streamlit Edition

A purple neon entertainment web app powered by **one Groq API key**.

## Features
- Movie search with title matching, available article image/poster, synopsis and source link.
- Music search that opens YouTube search results for the selected song/artist.
- Game search with available artwork, source information, and Groq-generated beginner guidance.
- Separate Groq-generated Movie, Music and Game quizzes.
- K-E-N AI entertainment assistant with chat history.
- Original K-E-N neon logo included in `assets/ken_logo.webp`.

## Run locally (Windows)

1. Install Python 3.10 or newer.
2. Open this project folder in VS Code / Terminal.
3. Install packages:

   ```powershell
   py -m pip install -r requirements.txt
   ```

4. Create `.streamlit/secrets.toml` by copying `.streamlit/secrets.toml.example`.
5. Put your real Groq key in `.streamlit/secrets.toml`:

   ```toml
   GROQ_API_KEY = "gsk_your_real_key_here"
   GROQ_MODEL = "openai/gpt-oss-120b"
   ```

6. Run:

   ```powershell
   py -m streamlit run app.py
   ```

## Deploy on GitHub + Streamlit Community Cloud

1. Create a new GitHub repository.
2. Upload all project files and folders. Keep `app.py`, `requirements.txt`, `README.md`, and `assets/`.
3. Do **NOT** upload your real API key or `.streamlit/secrets.toml`.
4. Go to https://share.streamlit.io/ and sign in with GitHub.
5. Click **Create app**, select your repository, branch, and `app.py` as the main file.
6. Before / during deployment, open **Advanced settings → Secrets** (or app Settings → Secrets) and paste:

   ```toml
   GROQ_API_KEY = "gsk_your_real_key_here"
   GROQ_MODEL = "openai/gpt-oss-120b"
   ```

7. Save and deploy. Streamlit will install packages from `requirements.txt`.

## API key security
- Never commit your real key to GitHub.
- `.streamlit/secrets.toml` is ignored by `.gitignore`.
- If a key was accidentally pushed to a public repository, revoke it in the Groq Console and create a new one.

## Notes
- No Pinecone key is required.
- Movie/game data and images are retrieved from public Wikipedia/Wikimedia APIs; an official poster is not guaranteed for every title.
- If an exact movie title has no close Wikipedia match, the app shows a no-match message instead of substituting an unrelated movie.
- Music playback opens YouTube search results in a new browser tab; the app does not host copyrighted audio.


## Model compatibility fix
The app now defaults to `openai/gpt-oss-120b` and checks the models visible to your Groq API key.
If the configured model is unavailable, it automatically tries another available supported model
(`openai/gpt-oss-20b` or `qwen/qwen3.8-27b`). This helps avoid failures when Groq retires model IDs.


## AI Lab features added

- **Speech-to-Text:** Upload audio and transcribe it with Groq Whisper (`whisper-large-v3-turbo`).
- **Text-to-Speech:** Generate speech with Groq's preset English or Saudi Arabic voices.
- **Speech-to-Speech / Speech Translation:** Transcribe an uploaded recording, translate it into English or Arabic, then speak the result.
- **Wake Word Detection:** Checks an uploaded recording transcript for a phrase. This is not an always-listening background wake-word service.
- **Audio Enhancement / Noise Cancellation:** Optional local `noisereduce` processing for uploaded WAV files.
- **Voice Cloning:** Not enabled. Groq TTS provides preset voices; this project does not clone a person's voice.
- **NLU / NLG / Text Summarization:** Groq-powered language tasks.
- **Image-to-Text / OCR / Visual Question Answering:** Groq vision model `qwen/qwen3.8-27b`.
- **Image Enhancement / Image-to-Image:** Local Pillow image adjustments and filters (not generative image editing).
- **Text-to-Image:** Prompt builder only. Groq does not provide an image-generation endpoint in this setup, so an image provider/model is needed to render images.
- **AI Agents / Function Calling:** Groq selects from a small allowlist of app functions; the app executes only those declared local functions.
- **AI Memory:** Session-only notes; they expire with the Streamlit session.
- **Vector Search:** Local lightweight TF-IDF similarity search over saved session notes (no Pinecone required).

### Notes and limitations

The original Groq API key is used for Groq text, vision, transcription and preset-voice TTS endpoints. Some features may depend on model access and account limits. Audio cleanup requires the optional packages in `requirements.txt`. The speech generation endpoint currently supports English and Saudi Arabic voices in this app. Wake word detection is upload-based, not a continuously running microphone listener. Voice cloning and actual text-to-image generation are deliberately not represented as working features because they are not provided by this Groq-only setup.
