import os
import re
import json
import io
from PIL import Image
import difflib
from urllib.parse import quote_plus
from pathlib import Path

import requests
import streamlit as st
from ai_features import (groq_transcribe, groq_tts, groq_text, groq_vision, simple_vector_search, enhance_image, transform_image)

# ------------------------------------------------------------
# K-E-N Entertainment Center — Streamlit Edition
# ------------------------------------------------------------
BASE_DIR = Path(__file__).parent
LOGO_PATH = BASE_DIR / "assets" / "ken_logo.webp"
WIKI_API = "https://en.wikipedia.org/w/api.php"
COMMONS_API = "https://commons.wikimedia.org/w/api.php"
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"

st.set_page_config(
    page_title="K-E-N | Entertainment Center",
    page_icon="💜",
    layout="wide",
    initial_sidebar_state="expanded",
)

BG = "#100b1b"
PANEL = "#211832"
PANEL2 = "#2c2042"
PURPLE = "#a855f7"
GLOW = "#d08aff"
TEXT = "#f6efff"
MUTED = "#b9a9cb"

st.markdown(
    f"""
    <style>
      .stApp {{ background: {BG}; color: {TEXT}; }}
      [data-testid="stSidebar"] {{ background: #191329; border-right: 1px solid #4b2b68; }}
      [data-testid="stHeader"] {{ background: rgba(16,11,27,.92); }}
      h1,h2,h3,p,label,span {{ color: {TEXT}; }}
      .ken-sub {{ color: {MUTED}; letter-spacing: 2px; font-size: .78rem; }}
      .ken-line {{ height: 2px; background: linear-gradient(90deg,{PURPLE},{GLOW},{PURPLE}); margin: .4rem 0 1.1rem; }}
      div.stButton > button, div.stFormSubmitButton > button {{
        background: {PURPLE}; color: white; border: 0; border-radius: 7px;
        font-weight: 700; min-height: 2.55rem;
      }}
      div.stButton > button:hover, div.stFormSubmitButton > button:hover {{
        background: {GLOW}; color: #160d22; border: 0;
      }}
      div[data-baseweb="input"] > div, div[data-baseweb="textarea"] > div,
      div[data-baseweb="select"] > div {{
        background: {PANEL2}; border-color: #563778; color: {TEXT};
      }}
      .ken-card {{
        background: {PANEL}; border: 1px solid #39244e; border-radius: 12px;
        padding: 1rem 1.15rem; margin: .3rem 0 .8rem;
      }}
      .ken-small {{ color: {MUTED}; font-size: .88rem; }}
      a {{ color: #d08aff !important; }}
      [data-testid="stMetric"] {{ background: {PANEL}; padding: 12px; border-radius: 10px; }}
    </style>
    """,
    unsafe_allow_html=True,
)

# API key is supplied through Streamlit Cloud Secrets or local environment.
def get_secret(name: str, default: str = "") -> str:
    try:
        value = st.secrets.get(name, default)
        if value:
            return str(value).strip()
    except Exception:
        pass
    return os.getenv(name, default).strip()


GROQ_API_KEY = get_secret("GROQ_API_KEY")
GROQ_MODEL = get_secret("GROQ_MODEL", "openai/gpt-oss-120b")

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "KEN-Entertainment-Center/2.0 (Streamlit app)"})


def list_groq_models():
    """Return model IDs visible to this API key."""
    try:
        response = SESSION.get(
            "https://api.groq.com/openai/v1/models",
            headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
            timeout=25,
        )
        if response.status_code != 200:
            return []
        return [
            item.get("id", "")
            for item in response.json().get("data", [])
            if item.get("id")
        ]
    except (requests.RequestException, ValueError):
        return []


def groq_chat(messages, json_mode=False, temperature=0.65):
    if not GROQ_API_KEY:
        raise RuntimeError(
            "Groq API key missing hai. Local .streamlit/secrets.toml ya Streamlit Cloud "
            "Settings → Secrets mein GROQ_API_KEY add karein."
        )

    # Prefer the configured model if it is available to this key.
    # Older model IDs are automatically replaced with an available current model.
    available = list_groq_models()
    preferred = GROQ_MODEL
    fallback_order = [
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b",
        "qwen/qwen3.8-27b",
    ]
    if available:
        if preferred in available:
            candidates = [preferred] + [m for m in fallback_order if m in available and m != preferred]
        else:
            candidates = [m for m in fallback_order if m in available]
            if not candidates:
                candidates = available[:1]
    else:
        candidates = [preferred] + [m for m in fallback_order if m != preferred]

    last_detail = ""
    for model_id in candidates:
        payload = {
            "model": model_id,
            "messages": messages,
            "temperature": temperature,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        try:
            response = SESSION.post(
                GROQ_API_URL,
                headers={
                    "Authorization": f"Bearer {GROQ_API_KEY}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=75,
            )
        except requests.RequestException as exc:
            raise RuntimeError(f"Groq connection error: {exc}") from exc

        if response.status_code == 401:
            raise RuntimeError("Groq API key invalid hai. Streamlit Secrets mein GROQ_API_KEY check karein.")
        if response.status_code == 429:
            raise RuntimeError("Groq rate limit/quota reached. Kuch dair baad dobara try karein.")

        if response.status_code == 404:
            try:
                last_detail = response.json().get("error", {}).get("message", response.text)
            except ValueError:
                last_detail = response.text
            continue

        if response.status_code >= 400:
            try:
                detail = response.json().get("error", {}).get("message", response.text)
            except ValueError:
                detail = response.text
            raise RuntimeError(f"Groq API error {response.status_code}: {detail}")

        data = response.json()
        content = data["choices"][0]["message"]["content"]
        if not content:
            raise RuntimeError(f"Groq model {model_id} returned an empty response.")
        return content.strip()

    raise RuntimeError(
        "Groq ke available models mein se koi bhi request accept nahi kar raha. "
        "Groq Console mein API key/model access check karein. "
        f"Last model error: {last_detail}"
    )


def normalize_title(value: str) -> str:
    value = value.lower().replace("&", " and ")
    value = re.sub(r"[^a-z0-9]+", " ", value)
    ignored = {"the", "a", "an", "film", "movie", "video", "game"}
    return " ".join(word for word in value.split() if word not in ignored)


def title_match_score(query: str, title: str) -> float:
    q, t = normalize_title(query), normalize_title(title)
    if not q or not t:
        return 0.0
    if q == t:
        return 1.0
    ratio = difflib.SequenceMatcher(None, q, t).ratio()
    q_words, t_words = set(q.split()), set(t.split())
    overlap = len(q_words & t_words)
    coverage = overlap / max(1, len(q_words))
    precision = overlap / max(1, len(t_words))
    token_score = 0.78 * coverage + 0.22 * precision
    if q in t or t in q:
        token_score = max(token_score, 0.92)
    return max(ratio, token_score)


@st.cache_data(ttl=3600, show_spinner=False)
def wikipedia_search(query: str):
    params = {
        "action": "query",
        "format": "json",
        "generator": "search",
        "gsrsearch": query,
        "gsrlimit": 15,
        "prop": "pageimages|extracts|info",
        "piprop": "thumbnail",
        "pithumbsize": 850,
        "exintro": 1,
        "explaintext": 1,
        "exchars": 5500,
        "inprop": "url",
    }
    response = SESSION.get(WIKI_API, params=params, timeout=25)
    response.raise_for_status()
    pages = response.json().get("query", {}).get("pages", {})
    items = []
    for page in pages.values():
        items.append({
            "rank": page.get("index", 9999),
            "title": page.get("title", ""),
            "extract": page.get("extract", ""),
            "image": page.get("thumbnail", {}).get("source"),
            "url": page.get("fullurl", ""),
        })
    return sorted(items, key=lambda item: item["rank"])


@st.cache_data(ttl=3600, show_spinner=False)
def commons_image_search(query: str):
    terms = [f'"{query}" film poster', f'"{query}" movie poster', f'"{query}"']
    for term in terms:
        params = {
            "action": "query",
            "format": "json",
            "generator": "search",
            "gsrsearch": term,
            "gsrnamespace": 6,
            "gsrlimit": 12,
            "prop": "imageinfo",
            "iiprop": "url",
            "iiurlwidth": 850,
        }
        response = SESSION.get(COMMONS_API, params=params, timeout=25)
        response.raise_for_status()
        pages = response.json().get("query", {}).get("pages", {})
        candidates = []
        for page in pages.values():
            info = page.get("imageinfo", [])
            if not info:
                continue
            filename = page.get("title", "").replace("File:", "")
            score = title_match_score(query, filename)
            if "poster" in filename.lower() or "cover" in filename.lower():
                score += 0.12
            image_url = info[0].get("thumburl") or info[0].get("url")
            if image_url:
                candidates.append((score, image_url))
        if candidates:
            candidates.sort(key=lambda item: item[0], reverse=True)
            if candidates[0][0] >= 0.30:
                return candidates[0][1]
    return None


def find_media_page(query: str, category: str):
    terms = [f'"{query}"', f'"{query}" {category}', f"{query} {category}", query]
    unique = {}
    for term in terms:
        try:
            for item in wikipedia_search(term):
                unique.setdefault(item["title"].casefold(), item)
        except requests.RequestException:
            continue

    results = list(unique.values())
    if not results:
        raise RuntimeError("Search service unavailable ya koi result nahi mila. Internet check karein.")

    ranked = sorted(
        results,
        key=lambda item: (
            title_match_score(query, item["title"]),
            bool(item.get("image")),
            -item.get("rank", 9999),
        ),
        reverse=True,
    )
    chosen = ranked[0]
    score = title_match_score(query, chosen["title"])
    if score < 0.48:
        suggestions = "\n".join(f"• {item['title']}" for item in ranked[:5])
        raise LookupError(
            f'"{query}" ka exact ya close matching title nahi mila.\n\n'
            f"Possible results:\n{suggestions}\n\n"
            "Spelling check karein. K-E-N ne unrelated title show nahi kiya."
        )

    if not chosen.get("image"):
        try:
            chosen["image"] = commons_image_search(chosen["title"])
        except requests.RequestException:
            pass
    return chosen


def render_media_result(item, requested_title: str, kind: str):
    left, right = st.columns([1, 2.8], gap="large")
    with left:
        if item.get("image"):
            st.image(item["image"], use_container_width=True)
        else:
            st.info(f"{kind} poster / artwork available nahi mila.")
    with right:
        st.subheader(item["title"])
        st.caption(f"Requested: {requested_title}")
        st.write(item.get("extract") or "Is title ki detailed information available nahi mili.")
        if item.get("url"):
            st.markdown(f"[Open source article]({item['url']})")


def make_quiz(category: str, topic: str):
    prompt = (
        f"Create exactly 5 multiple-choice quiz questions specifically about {category}: {topic}. "
        "Use reliable, well-known facts and avoid uncertain trivia. "
        "Return JSON only in this exact shape: "
        '{"questions":[{"question":"...","options":["A","B","C","D"],'
        '"answer":0,"explanation":"..."}]}. '
        "Exactly four options per question. answer must be integer 0, 1, 2 or 3."
    )
    raw = groq_chat(
        [
            {"role": "system", "content": "You are a careful entertainment quiz creator. Return valid JSON only."},
            {"role": "user", "content": prompt},
        ],
        json_mode=True,
        temperature=0.55,
    )
    try:
        questions = json.loads(raw).get("questions", [])
    except json.JSONDecodeError as exc:
        raise RuntimeError("Groq ne valid quiz JSON return nahi kiya. Dobara try karein.") from exc
    if len(questions) != 5:
        raise RuntimeError("Quiz format invalid. Dobara try karein.")
    for question in questions:
        if len(question.get("options", [])) != 4 or question.get("answer") not in [0, 1, 2, 3]:
            raise RuntimeError("Quiz options/answer format invalid. Dobara try karein.")
    return questions


def show_header():
    left, right = st.columns([5, 1.15], vertical_alignment="center")
    with left:
        st.title("K-E-N | Entertainment Center")
        st.markdown('<div class="ken-sub">MOVIES • MUSIC • GAMES • AI</div>', unsafe_allow_html=True)
    with right:
        if LOGO_PATH.exists():
            st.image(str(LOGO_PATH), use_container_width=True)
        else:
            st.markdown("## 💜 K-E-N")
    st.markdown('<div class="ken-line"></div>', unsafe_allow_html=True)


def movie_page():
    st.header("🎬 Movie Search")
    st.caption("Search a movie title to see its poster and available reference details.")
    with st.form("movie_search_form"):
        query = st.text_input("Movie name", placeholder="e.g. Spider-Man: Brand New Day")
        submitted = st.form_submit_button("Search Movie", use_container_width=True)
    if submitted:
        if not query.strip():
            st.warning("Movie ka naam enter karein.")
        else:
            try:
                with st.spinner("Searching exact movie title and poster..."):
                    item = find_media_page(query.strip(), "film movie")
                st.session_state.movie_result = (query.strip(), item)
            except LookupError as exc:
                st.session_state.movie_result = None
                st.warning(str(exc))
            except Exception as exc:
                st.error(str(exc))
    if st.session_state.get("movie_result"):
        requested, item = st.session_state.movie_result
        render_media_result(item, requested, "Movie")


def music_page():
    st.header("🎵 Music Search")
    st.caption("Search a song or artist and open matching YouTube results.")
    with st.form("music_search_form"):
        query = st.text_input("Song or artist", placeholder="e.g. Atif Aslam songs")
        submitted = st.form_submit_button("Search Music", use_container_width=True)
    if submitted:
        if not query.strip():
            st.warning("Song ya artist ka naam enter karein.")
        else:
            st.session_state.music_query = query.strip()
    song = st.session_state.get("music_query")
    if song:
        st.success(f"Selected: {song}")
        url = "https://www.youtube.com/results?search_query=" + quote_plus(song)
        st.link_button("▶ Search / Play on YouTube", url, use_container_width=True)


def game_page():
    st.header("🎮 Game Search")
    st.caption("Find a game, view available artwork, and get beginner guidance and company details.")
    with st.form("game_search_form"):
        query = st.text_input("Game name", placeholder="e.g. Minecraft")
        submitted = st.form_submit_button("Search Game", use_container_width=True)
    if submitted:
        if not query.strip():
            st.warning("Game ka naam enter karein.")
        else:
            try:
                with st.spinner("Searching game and preparing beginner guide..."):
                    item = find_media_page(query.strip(), "video game")
                    guide = groq_chat([
                        {
                            "role": "system",
                            "content": (
                                "You are K-E-N Game Guide. Use the supplied source only for factual "
                                "company/developer claims. If developer/publisher is not supported, "
                                "say it is not confirmed. Give beginner first steps as general guidance "
                                "and clearly label any advice that is not a verified walkthrough."
                            ),
                        },
                        {
                            "role": "user",
                            "content": (
                                f"Game title: {item['title']}\n"
                                f"Source: {item.get('extract', '')[:4500]}\n\n"
                                "Explain: short overview, developer/company (only if source supports it), "
                                "and 3 practical things a new player should do first."
                            ),
                        },
                    ])
                st.session_state.game_result = (query.strip(), item, guide)
            except LookupError as exc:
                st.session_state.game_result = None
                st.warning(str(exc))
            except Exception as exc:
                st.error(str(exc))
    if st.session_state.get("game_result"):
        requested, item, guide = st.session_state.game_result
        render_media_result(item, requested, "Game")
        st.markdown("### 🕹️ Beginner Guide & Company")
        st.markdown(guide)


def quiz_page():
    st.header("🧠 Entertainment Quizzes")
    st.caption("Movie, Music aur Game ke apne separate quizzes.")
    category = st.selectbox("Choose quiz category", ["Movie", "Music", "Game"])
    placeholder = {
        "Movie": "Enter movie name",
        "Music": "Enter song or artist name",
        "Game": "Enter game name",
    }[category]
    topic = st.text_input("Quiz topic", placeholder=placeholder, key="quiz_topic")
    if st.button("✨ Create Quiz", use_container_width=True):
        if not topic.strip():
            st.warning("Pehle movie, song ya game ka naam enter karein.")
        else:
            try:
                with st.spinner("Groq is preparing your quiz..."):
                    questions = make_quiz(category, topic.strip())
                st.session_state.quiz_data = {
                    "category": category,
                    "topic": topic.strip(),
                    "questions": questions,
                    "index": 0,
                    "score": 0,
                    "answers": {},
                    "finished": False,
                }
            except Exception as exc:
                st.error(str(exc))

    quiz = st.session_state.get("quiz_data")
    if not quiz:
        st.info("Choose a category and topic to start a quiz.")
        return

    st.markdown(f"### {quiz['category']} Quiz: {quiz['topic']}")
    if quiz["finished"]:
        st.success(f"Quiz complete! Your score: {quiz['score']}/5")
        if st.button("Start another quiz"):
            del st.session_state["quiz_data"]
            st.rerun()
        return

    index = quiz["index"]
    question = quiz["questions"][index]
    st.progress(index / 5, text=f"Question {index + 1} of 5")
    st.markdown(f"#### {question['question']}")
    choice = st.radio(
        "Choose your answer",
        question["options"],
        key=f"quiz_choice_{index}",
        index=None,
    )
    if st.button("Submit Answer", key=f"submit_quiz_{index}"):
        if choice is None:
            st.warning("Answer select karein.")
        else:
            selected = question["options"].index(choice)
            correct = selected == question["answer"]
            if correct:
                quiz["score"] += 1
            quiz["answers"][index] = {
                "correct": correct,
                "selected": choice,
                "right": question["options"][question["answer"]],
                "explanation": question.get("explanation", ""),
            }
            st.session_state.quiz_data = quiz
            st.rerun()

    answer = quiz["answers"].get(index)
    if answer:
        if answer["correct"]:
            st.success("Correct! " + answer["explanation"])
        else:
            st.error(f"Correct answer: {answer['right']}. {answer['explanation']}")
        if st.button("Next Question" if index < 4 else "See Result", key=f"next_quiz_{index}"):
            if index == 4:
                quiz["finished"] = True
            else:
                quiz["index"] += 1
            st.session_state.quiz_data = quiz
            st.rerun()


def ai_page():
    st.header("✨ K-E-N AI Assistant")
    st.caption("Movies, games, songs, artists, developers aur entertainment recommendations ke baare mein poochhein.")
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = [
            {
                "role": "assistant",
                "content": "Assalam-o-Alaikum! Main K-E-N AI hoon. Movies, games aur songs ke baare mein poochho. 💜",
            }
        ]
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    prompt = st.chat_input("Ask K-E-N about movies, games or songs...")
    if prompt:
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            try:
                with st.spinner("K-E-N is thinking..."):
                    messages = [{
                        "role": "system",
                        "content": (
                            "You are K-E-N AI Assistant, helpful with movies, video games, music, "
                            "songs, singers, developers and entertainment recommendations. "
                            "Reply in the user's language, including Roman Urdu. Be honest about uncertainty."
                        ),
                    }]
                    messages.extend(st.session_state.chat_history[-10:])
                    answer = groq_chat(messages)
                st.markdown(answer)
                st.session_state.chat_history.append({"role": "assistant", "content": answer})
            except Exception as exc:
                st.error(str(exc))



def ai_lab_page():
    st.header("🧪 K-E-N AI Lab")
    st.caption("Multimodal AI: text + image + audio workflows, agents, memory, vector search aur image tools — Groq + local Python utilities.")
    with st.expander("Included feature checklist", expanded=False):
        st.write("AI Agents • Function Calling • Vector Search • AI Memory • Multimodal AI • Speech Translation • Image-to-Text • Text-to-Image prompt builder • Image-to-Image filters • OCR • Image Enhancement • Visual Question Answering • NLU • NLG • Text Summarization • Speech-to-Speech • Wake Word Detection (uploaded audio) • Audio Enhancement • Noise Cancellation • Voice Cloning (not available in Groq-only setup)")
    if not GROQ_API_KEY:
        st.warning("AI features use karne ke liye Streamlit Secrets mein GROQ_API_KEY add karein. Local image tools phir bhi kaam kar sakte hain.")

    voice_tab, language_tab, vision_tab, image_tab, agent_tab = st.tabs([
        "🎙️ Speech & Audio", "🧠 Language AI", "👁️ Vision & OCR", "🖼️ Image Tools", "🤖 Agents & Memory"
    ])

    with voice_tab:
        st.subheader("Speech-to-Text (STT)")
        audio = st.file_uploader("Audio upload karein", type=["wav", "mp3", "m4a", "ogg", "flac", "webm", "mp4"], key="stt_audio")
        lang = st.selectbox("Audio language", ["Auto detect", "en", "ur", "hi", "ar", "es", "fr", "de"], key="stt_lang")
        if st.button("🎧 Transcribe Audio", key="run_stt", disabled=not (audio and GROQ_API_KEY)):
            try:
                with st.spinner("Audio ko text mein convert kar rahe hain..."):
                    transcript = groq_transcribe(GROQ_API_KEY, audio.getvalue(), audio.name, lang)
                st.session_state.last_transcript = transcript
                st.success("Transcription complete")
                st.text_area("Transcript", transcript, height=150)
            except Exception as exc:
                st.error(str(exc))

        st.divider()
        st.subheader("Text-to-Speech (TTS)")
        tts_text = st.text_area("Text jo bolwana hai", key="tts_text", placeholder="Type something in English or Arabic...")
        tts_lang = st.selectbox("TTS voice language", ["English", "Arabic (Saudi)"], key="tts_lang")
        if st.button("🔊 Generate Speech", key="run_tts", disabled=not (tts_text.strip() and GROQ_API_KEY)):
            try:
                with st.spinner("Voice generate ho rahi hai..."):
                    audio_out = groq_tts(GROQ_API_KEY, tts_text, tts_lang)
                st.audio(audio_out, format="audio/wav")
                st.download_button("Download audio", audio_out, "ken_speech.wav", "audio/wav")
            except Exception as exc:
                st.error(str(exc))

        st.divider()
        st.subheader("Speech-to-Speech (STS) & Speech Translation")
        st.caption("Audio → transcription → AI translation/response → generated spoken answer. Groq TTS currently supports English and Saudi Arabic voices.")
        sts_audio = st.file_uploader("Upload voice message", type=["wav", "mp3", "m4a", "ogg", "flac", "webm"], key="sts_audio")
        target_language = st.selectbox("Translate / reply language", ["English", "Arabic"], key="sts_target")
        if st.button("🗣️ Run Speech-to-Speech", key="run_sts", disabled=not (sts_audio and GROQ_API_KEY)):
            try:
                with st.spinner("Listening, translating and preparing voice..."):
                    spoken = groq_transcribe(GROQ_API_KEY, sts_audio.getvalue(), sts_audio.name)
                    translated = groq_text(GROQ_API_KEY, GROQ_MODEL, f"Translate this speech into {target_language}. Return only the translation:\n\n{spoken}", "You are a precise translator.")
                    speech_lang = "Arabic (Saudi)" if target_language == "Arabic" else "English"
                    spoken_reply = groq_tts(GROQ_API_KEY, translated, speech_lang)
                st.markdown("**Recognized speech**")
                st.write(spoken)
                st.markdown(f"**{target_language} translation**")
                st.write(translated)
                st.audio(spoken_reply, format="audio/wav")
                st.download_button("Download translated voice", spoken_reply, "ken_speech_translation.wav", "audio/wav")
            except Exception as exc:
                st.error(str(exc))

        st.divider()
        st.subheader("Wake Word Detection")
        st.caption("Uploaded recording mein phrase detect karta hai (always-on background listening nahi).")
        wake_audio = st.file_uploader("Recording upload karein", type=["wav", "mp3", "m4a", "ogg", "webm"], key="wake_audio")
        wake_phrase = st.text_input("Wake phrase", "Hey K-E-N", key="wake_phrase")
        if st.button("Detect Wake Phrase", key="run_wake", disabled=not (wake_audio and GROQ_API_KEY)):
            try:
                spoken = groq_transcribe(GROQ_API_KEY, wake_audio.getvalue(), wake_audio.name)
                st.write("**Detected transcript:**", spoken)
                if wake_phrase.casefold() in spoken.casefold():
                    st.success(f'Wake phrase detected: "{wake_phrase}"')
                else:
                    st.info("Wake phrase is recording mein nahi mili.")
            except Exception as exc:
                st.error(str(exc))

        st.divider()
        st.subheader("Noise Cancellation & Audio Enhancement")
        noise_audio = st.file_uploader("WAV audio upload karein", type=["wav"], key="noise_audio")
        st.caption("Noise reduction ke liye optional noisereduce package use hota hai. Isay WAV file par apply karein.")
        if st.button("Clean Audio", key="clean_audio", disabled=not noise_audio):
            try:
                import numpy as np
                import noisereduce as nr
                import soundfile as sf
                samples, sample_rate = sf.read(io.BytesIO(noise_audio.getvalue()))
                cleaned = nr.reduce_noise(y=samples, sr=sample_rate)
                out = io.BytesIO()
                sf.write(out, cleaned, sample_rate, format="WAV")
                st.audio(out.getvalue(), format="audio/wav")
                st.download_button("Download cleaned WAV", out.getvalue(), "ken_cleaned_audio.wav", "audio/wav")
            except ImportError:
                st.warning("Audio cleanup packages install nahi hain. requirements.txt install karke app restart karein.")
            except Exception as exc:
                st.error(str(exc))

        st.divider()
        st.subheader("Voice Cloning")
        st.info("Voice cloning is not enabled in this Groq-only build. Groq TTS offers preset voices, not user voice cloning. K-E-N uses preset voices instead of copying a real person's voice.")

    with language_tab:
        st.subheader("Natural Language Understanding (NLU) & Generation (NLG)")
        nlu_text = st.text_area("Text / question", key="nlu_text")
        nlu_task = st.selectbox("Task", ["Understand intent and key entities", "Generate a helpful response", "Sentiment analysis", "Rewrite clearly"], key="nlu_task")
        if st.button("Run Language AI", key="run_nlu", disabled=not (nlu_text.strip() and GROQ_API_KEY)):
            try:
                result = groq_text(GROQ_API_KEY, GROQ_MODEL, f"Task: {nlu_task}\nText:\n{nlu_text}", "You are K-E-N's language understanding and generation engine.")
                st.markdown(result)
            except Exception as exc:
                st.error(str(exc))

        st.divider()
        st.subheader("Text Summarization")
        long_text = st.text_area("Paste text to summarize", height=170, key="summary_text")
        summary_style = st.selectbox("Summary style", ["Short bullets", "One paragraph", "Detailed summary"], key="summary_style")
        if st.button("Summarize", key="run_summary", disabled=not (long_text.strip() and GROQ_API_KEY)):
            try:
                result = groq_text(GROQ_API_KEY, GROQ_MODEL, f"Summarize this text as {summary_style}:\n\n{long_text}", "Summarize faithfully. Do not invent facts.")
                st.write(result)
            except Exception as exc:
                st.error(str(exc))

    with vision_tab:
        st.subheader("Image-to-Text, OCR & Visual Question Answering")
        st.caption("Groq vision model Qwen 3.8 27B image understanding ke liye use hota hai.")
        vision_file = st.file_uploader("Image upload karein", type=["png", "jpg", "jpeg", "webp"], key="vision_image")
        if vision_file:
            st.image(vision_file, caption="Uploaded image", use_container_width=True)
        vision_question = st.text_input("Image ke baare mein kya poochna hai?", "Describe this image in detail.", key="vision_question")
        vision_mode = st.selectbox("Vision task", ["Image-to-Text description", "OCR — extract all readable text", "Visual Question Answering"], key="vision_mode")
        if st.button("Analyze Image", key="run_vision", disabled=not (vision_file and GROQ_API_KEY)):
            try:
                prompts = {
                    "Image-to-Text description": "Describe the image accurately, including visible objects and scene.",
                    "OCR — extract all readable text": "Extract all readable text from this image. Preserve line breaks where useful. If no text is visible, say so.",
                    "Visual Question Answering": vision_question,
                }
                with st.spinner("Image analyze ho rahi hai..."):
                    result = groq_vision(GROQ_API_KEY, vision_file.getvalue(), prompts[vision_mode], vision_file.type or "image/png")
                st.markdown(result)
            except Exception as exc:
                st.error(str(exc))

    with image_tab:
        st.subheader("Image Enhancement & Image-to-Image")
        image_file = st.file_uploader("Image upload karein", type=["png", "jpg", "jpeg", "webp"], key="edit_image")
        if image_file:
            original = Image.open(image_file)
            col1, col2 = st.columns(2)
            with col1:
                st.caption("Original")
                st.image(original, use_container_width=True)
            operation = st.selectbox("Image-to-Image operation", ["Enhance", "Black & white", "Sepia", "Blur", "Sharpen", "Flip horizontal", "Rotate 90°"], key="image_operation")
            if st.button("Apply Image Tool", key="apply_image_tool"):
                try:
                    edited = enhance_image(original) if operation == "Enhance" else transform_image(original, operation)
                    with col2:
                        st.caption("Result")
                        st.image(edited, use_container_width=True)
                    out = io.BytesIO()
                    edited.save(out, format="PNG")
                    st.download_button("Download edited image", out.getvalue(), "ken_edited_image.png", "image/png")
                except Exception as exc:
                    st.error(str(exc))
        st.divider()
        st.subheader("Text-to-Image")
        st.info("Groq API currently provides language, vision and audio endpoints, not image generation. This tool prepares a detailed image prompt; actual image rendering needs a separate image-generation service/model.")
        image_prompt = st.text_area("Describe the image you want to create", key="text_to_image_prompt")
        if st.button("Build Image Prompt", key="build_image_prompt", disabled=not image_prompt.strip()):
            st.code(f"High-quality digital artwork. {image_prompt.strip()}. Detailed composition, clean lighting, high resolution.")
            st.caption("Prompt prepared. No fake generated image is shown.")

    with agent_tab:
        st.subheader("AI Agents & Function Calling")
        st.caption("Agent user request ko samajh kar allowed built-in tools select karta hai.")
        agent_request = st.text_input("Ask the K-E-N agent", key="agent_request", placeholder="Summarize this topic / search my saved notes...")
        if st.button("Run Agent", key="run_agent", disabled=not (agent_request.strip() and GROQ_API_KEY)):
            try:
                # Function-calling style agent: model selects a declared local tool;
                # the app executes only these safe, explicitly implemented functions.
                tool_specs = [
                    {"type": "function", "function": {"name": "search_saved_memory", "description": "Search the user's session-only saved notes by meaning.", "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
                    {"type": "function", "function": {"name": "save_session_memory", "description": "Save a short user-provided note into this Streamlit session.", "parameters": {"type": "object", "properties": {"note": {"type": "string"}}, "required": ["note"]}}},
                    {"type": "function", "function": {"name": "summarize_request", "description": "Summarize the user's supplied text or request.", "parameters": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}}},
                ]
                agent_response = requests.post(
                    GROQ_API_URL,
                    headers={"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"},
                    json={"model": GROQ_MODEL, "messages": [
                        {"role": "system", "content": "You are K-E-N Agent. Use a declared tool when useful. Do not claim a tool ran until its result is returned."},
                        {"role": "user", "content": agent_request}],
                        "tools": tool_specs, "tool_choice": "auto"}, timeout=90)
                if agent_response.status_code >= 400:
                    raise RuntimeError(f"Function calling error {agent_response.status_code}: {agent_response.text[:500]}")
                message = agent_response.json()["choices"][0]["message"]
                calls = message.get("tool_calls") or []
                if not calls:
                    st.markdown(message.get("content", "Agent returned no response."))
                else:
                    for call in calls:
                        function = call.get("function", {})
                        name = function.get("name")
                        args = json.loads(function.get("arguments") or "{}")
                        if name == "search_saved_memory":
                            result = simple_vector_search(args.get("query", ""), st.session_state.get("ken_memories", []))
                            st.markdown("**Function:** `search_saved_memory`")
                            st.write(result if result else "No relevant saved memory found.")
                        elif name == "save_session_memory":
                            note = str(args.get("note", "")).strip()
                            if note:
                                st.session_state.setdefault("ken_memories", []).append(note)
                                st.success("Function executed: note saved for this session.")
                            else:
                                st.warning("Empty note was not saved.")
                        elif name == "summarize_request":
                            result = groq_text(GROQ_API_KEY, GROQ_MODEL, args.get("text", ""), "Summarize faithfully without adding facts.")
                            st.markdown("**Function:** `summarize_request`")
                            st.markdown(result)
                        else:
                            st.warning("Model requested an unknown tool; it was not executed.")
            except Exception as exc:
                st.error(str(exc))

        st.divider()
        st.subheader("AI Memory & Vector Search")
        if "ken_memories" not in st.session_state:
            st.session_state.ken_memories = []
        memory_text = st.text_area("Save a note / preference / fact for this session", key="memory_text")
        mcol1, mcol2 = st.columns(2)
        with mcol1:
            if st.button("Save Memory", key="save_memory", disabled=not memory_text.strip()):
                st.session_state.ken_memories.append(memory_text.strip())
                st.success("Memory saved for this browser session.")
        with mcol2:
            if st.button("Clear Memories", key="clear_memory"):
                st.session_state.ken_memories = []
                st.info("Session memories cleared.")
        if st.session_state.ken_memories:
            st.write("**Saved memories**")
            for idx, memory in enumerate(st.session_state.ken_memories, 1):
                st.write(f"{idx}. {memory}")
            search_query = st.text_input("Search saved memories", key="memory_search")
            if st.button("Vector Search", key="run_vector_search", disabled=not search_query.strip()):
                matches = simple_vector_search(search_query, st.session_state.ken_memories)
                st.write(matches if matches else "No relevant matches.")
        st.caption("AI Memory is session-only in this version; it clears when the Streamlit session expires. Vector search is a lightweight local TF-IDF similarity search, not a hosted vector database.")


def main():
    if "movie_result" not in st.session_state:
        st.session_state.movie_result = None
    show_header()

    with st.sidebar:
        st.markdown("## 💜 K-E-N")
        st.caption("Entertainment Center")
        page = st.radio(
            "Navigation",
            ["Movie Search", "Music Search", "Game Search", "Quizzes", "K-E-N AI", "AI Lab"],
            label_visibility="collapsed",
        )
        st.markdown("---")
        if GROQ_API_KEY:
            st.success("Groq API: Connected")
        else:
            st.warning("Groq API key not configured")
        st.caption("Powered by Groq • Streamlit")

    if page == "Movie Search":
        movie_page()
    elif page == "Music Search":
        music_page()
    elif page == "Game Search":
        game_page()
    elif page == "Quizzes":
        quiz_page()
    elif page == "K-E-N AI":
        ai_page()
    else:
        ai_lab_page()


if __name__ == "__main__":
    main()
