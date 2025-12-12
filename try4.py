import tkinter as tk
from tkinter import scrolledtext, ttk, messagebox
import threading
import queue
import json
import os
from datetime import datetime
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from llama_cpp import Llama
import pyttsx3
from vosk import Model, KaldiRecognizer
import pyaudio

# ====================== SPEECH QUEUE (FIXED REPEATED SPEECH) ======================
speech_queue = queue.Queue()


def speaker_worker():
    engine = pyttsx3.init()
    engine.setProperty('rate', 140)  # Calm, slow, divine pace

    # Hindi + Deep Calm Krishna Voice (works on Windows with Microsoft Hari/David or SAPI voices)
    voices = engine.getProperty('voices')
    for voice in voices:
        if 'hindi' in voice.name.lower() or 'india' in voice.name.lower() or 'zira' in voice.name.lower():
            engine.setProperty('voice', voice.id)
            break
    else:
        engine.setProperty('voice', voices[0].id)  # Fallback

    while True:
        text = speech_queue.get()
        if text is None:
            break
        engine.say(text)
        engine.runAndWait()
        speech_queue.task_done()


threading.Thread(target=speaker_worker, daemon=True).start()

# ====================== LOAD MODELS ======================
print("ॐ नमो भगवते वासुदेवाय | Loading Gita AI...")

embed_model = SentenceTransformer("all-MiniLM-L6-v2")

with open("Bhagavad Gita.txt", "r", encoding="utf-8", errors="ignore") as f:
    text = f.read()
chunks = [p.strip() for p in text.split("\n\n") if p.strip()]
embeddings = embed_model.encode(chunks)

llm = Llama(model_path="Llama-3.2-3B-Instruct-Q4_0.gguf", n_ctx=4096, n_threads=8, verbose=False)

# Vosk Hindi model (download from: https://alphacephei.com/vosk/models)
# Use: vosk-model-small-hi-0.22
try:
    model = Model("vosk-model-small-hi-0.22")  # Hindi STT
except:
    model = Model("vosk-model-small-en-us-0.15")  # Fallback English
    print("Hindi STT model not found → using English")

recognizer = KaldiRecognizer(model, 16000)
p = pyaudio.PyAudio()

# ====================== CHAT HISTORY ======================
HISTORY_FILE = "gita_chat_history.json"


def load_history():
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


def save_history(history):
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)


chat_history = load_history()


# ====================== CORE FUNCTIONS ======================
def search_context(query, top_k=3):
    query_vec = embed_model.encode([query])
    scores = cosine_similarity(query_vec, embeddings).flatten()
    idx = scores.argsort()[::-1][:top_k]
    return "\n\n".join(chunks[i] for i in idx)


def generate_answer(question, context):
    prompt = f"""निम्नलिखित भगवद्गीता के श्लोकों के आधार पर संक्षिप्त और दिव्य उत्तर दें:

संदर्भ:
{context}

प्रश्न: {question}

उत्तर (सरल, शांत, कृष्ण की तरह):"""
    output = llm(prompt, max_tokens=300, temperature=0.6, stop=["प्रश्न:", "संदर्भ:"])
    return output["choices"][0]["text"].strip()


def speak(text):
    hindi_text = text.replace("AI:", "कृष्ण कहते हैं:").replace("Gita", "गीता")
    speech_queue.put(hindi_text)


# ====================== BEAUTIFUL GUI ======================
root = tk.Tk()
root.title("🪈 श्रीमद् भगवद्गीता AI - कृष्ण से बात करें")
root.geometry("850x750")
root.configure(bg="#0a1a0a")

# Title Bar
title_frame = tk.Frame(root, bg="#001a00", relief=tk.RAISED, bd=4)
title_frame.pack(fill=tk.X, pady=(0, 10))
tk.Label(title_frame, text="ॐ श्री कृष्णाय नमः", font=("Arial", 22, "bold"),
         fg="#ffd700", bg="#001a00").pack(pady=8)
tk.Label(title_frame, text="भगवद्गीता से पूछें • हिंदी में बोलें • दिव्य उत्तर पाएँ",
         font=("Arial", 12), fg="#00ff9d", bg="#001a00").pack()

# Chat Display
style = ttk.Style()
style.theme_use('clam')
style.configure("TScrollbar", background="#003300", troughcolor="#001a00")

chat_frame = tk.Frame(root, bg="#0a1a0a")
chat_frame.pack(padx=20, pady=10, fill=tk.BOTH, expand=True)

chat_window = scrolledtext.ScrolledText(
    chat_frame,
    wrap=tk.WORD,
    bg="#001a00",
    fg="#00ff9d",
    font=("Segoe UI", 12),
    bd=8,
    relief=tk.SUNKEN,
    insertbackground="#00ff9d"
)
chat_window.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

scrollbar = ttk.Scrollbar(chat_frame, command=chat_window.yview)
scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
chat_window.config(yscrollcommand=scrollbar.set)

# Load history
for entry in chat_history[-20:]:  # Last 20 messages
    role = "आप" if entry["role"] == "user" else "कृष्ण"
    chat_window.insert(tk.END, f"{role}: {entry['content']}\n\n")
chat_window.see(tk.END)

# Input Area
input_frame = tk.Frame(root, bg="#0a1a0a")
input_frame.pack(padx=20, pady=10, fill=tk.X)

entry = tk.Entry(input_frame, font=("Arial", 14), bg="#003300", fg="#00ff9d", insertbackground="#00ff9d")
entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 10))
entry.insert(0, "यहाँ अपना प्रश्न लिखें या बोलें...")


def clear_placeholder(e):
    if entry.get() == "यहाँ अपना प्रश्न लिखें या बोलें...":
        entry.delete(0, tk.END)


entry.bind("<FocusIn>", clear_placeholder)

# Buttons
btn_frame = tk.Frame(root, bg="#0a1a0a")
btn_frame.pack(pady=10)

tk.Button(btn_frame, text="🪈 पूछें", font=("Arial", 14, "bold"), bg="#006400", fg="gold",
          command=lambda: ai_process()).pack(side=tk.LEFT, padx=15)
tk.Button(btn_frame, text="माइक", font=("Arial", 16), bg="#8B0000", fg="white",
          command=lambda: threading.Thread(target=voice_input, daemon=True).start()).pack(side=tk.LEFT, padx=15)
tk.Button(btn_frame, text="इतिहास मिटाएँ", font=("Arial", 10), bg="#330000", fg="white",
          command=lambda: [chat_window.delete(1.0, tk.END), chat_history.clear(), save_history([])]).pack(side=tk.LEFT,
                                                                                                          padx=15)


# ====================== AI PROCESS ======================
def ai_process():
    user_q = entry.get().strip()
    if not user_q or user_q == "यहाँ अपना प्रश्न लिखें या बोलें...":
        return
    entry.delete(0, tk.END)

    chat_window.insert(tk.END, f"आप: {user_q}\n\n")
    chat_window.see(tk.END)
    chat_history.append({"role": "user", "content": user_q})

    def run():
        context = search_context(user_q)
        answer = generate_answer(user_q, context)
        chat_window.insert(tk.END, f"कृष्ण: {answer}\n\n")
        chat_window.see(tk.END)
        chat_history.append({"role": "ai", "content": answer})
        save_history(chat_history)
        speak(answer)

    threading.Thread(target=run, daemon=True).start()


# ====================== VOICE INPUT ======================
def voice_input():
    chat_window.insert(tk.END, "बोल रहे हैं कृष्ण... 🪈\n")
    chat_window.see(tk.END)

    stream = p.open(format=pyaudio.paInt16, channels=1, rate=16000, input=True, frames_per_buffer=8000)
    recognizer = KaldiRecognizer(model, 16000)

    while True:
        data = stream.read(4000, exception_on_overflow=False)
        if recognizer.AcceptWaveform(data):
            result = json.loads(recognizer.Result())
            text = result.get("text", "")
            if text:
                stream.stop_stream()
                stream.close()
                entry.delete(0, tk.END)
                entry.insert(0, text.capitalize())
                chat_window.insert(tk.END, f"आपने कहा: {text}\n\n")
                chat_window.see(tk.END)
                ai_process()
                break


# Enter key
entry.bind("<Return>", lambda e: ai_process())


# Cleanup
def on_close():
    speech_queue.put(None)
    save_history(chat_history)
    root.destroy()


root.protocol("WM_DELETE_WINDOW", on_close)
root.mainloop()