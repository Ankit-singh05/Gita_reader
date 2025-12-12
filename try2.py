import tkinter as tk
from tkinter import scrolledtext
import threading
import queue
import json
import os
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from llama_cpp import Llama
from vosk import Model, KaldiRecognizer
import pyaudio
from piper.voice import PiperVoice
import sounddevice as sd
import numpy as np

# ============================================================
#               1. LOAD PIPER NATURAL HINDI VOICE
# ============================================================

VOICE_PATH = "piper/hi_IN-rohan-medium.onnx"
voice = PiperVoice.load(VOICE_PATH)

def speak(text):
    print("Speaking:", text)

    pcm = b""  # final audio bytes

    # Piper returns AudioChunk objects → extract chunk.data
    for chunk in voice.synthesize(text):
        pcm += chunk.data   # append raw PCM bytes

    # Convert to numpy array
    audio_np = np.frombuffer(pcm, dtype=np.int16)

    # Play audio
    sd.play(audio_np, 22050)
    sd.wait()




# ============================================================
#               2. LOAD HINDI SPEECH-TO-TEXT
# ============================================================

vosk_model = Model("models/vosk-model-small-hi-0.22")
recognizer = KaldiRecognizer(vosk_model, 16000)
audio_stream = pyaudio.PyAudio()

def listen_hindi():
    """Convert Hindi speech to text"""
    stream = audio_stream.open(
        format=pyaudio.paInt16, channels=1,
        rate=16000, input=True, frames_per_buffer=4096
    )

    print("🎤 सुन रहा हूँ... हिंदी बोलें...")

    while True:
        data = stream.read(4096, exception_on_overflow=False)

        if recognizer.AcceptWaveform(data):
            text = json.loads(recognizer.Result()).get("text", "")
            if text.strip():
                stream.stop_stream()
                stream.close()
                return text


# ============================================================
#               3. LOAD EMBEDDING MODEL + TEXT
# ============================================================

embed_model = SentenceTransformer("all-MiniLM-L6-v2")

with open("Bhagavad Gita.txt", "r", encoding="utf-8", errors="ignore") as f:
    full_text = f.read()

chunks = [c.strip() for c in full_text.split("\n\n") if c.strip()]
embeddings = embed_model.encode(chunks)

def search_context(query, top_k=3):
    vec = embed_model.encode([query])
    scores = cosine_similarity(vec, embeddings).flatten()
    idx = scores.argsort()[::-1][:top_k]
    return "\n\n".join(chunks[i] for i in idx)


# ============================================================
#               4. LOAD LLAMA 3.2 INFERENCE MODEL
# ============================================================

llm = Llama(
    model_path="Llama-3.2-3B-Instruct-Q4_0.gguf",
    n_ctx=4096,
    n_threads=8
)

def generate_answer(question, context):
    prompt = f"""
आप भगवान श्री कृष्ण हैं। केवल हिंदी में शांत और दिव्य जवाब दें।

संदर्भ:
{context}

प्रश्न:
{question}

उत्तर (केवल हिंदी में):
"""
    out = llm(prompt, max_tokens=300, temperature=0.6)
    return out["choices"][0]["text"].strip()


# ============================================================
#               5. GUI (Glass UI)
# ============================================================

root = tk.Tk()
root.title("श्री कृष्ण AI")
root.geometry("900x700")
root.configure(bg="#0d0d0d")

chat = scrolledtext.ScrolledText(
    root, bg="#121212", fg="#00ffad",
    font=("Segoe UI", 14), wrap=tk.WORD
)
chat.pack(padx=20, pady=20, fill=tk.BOTH, expand=True)

entry = tk.Entry(root, font=("Segoe UI", 16), bg="#1e1e1e", fg="white")
entry.pack(padx=20, pady=10, fill=tk.X)


# ============================================================
#               6. MAIN LOGIC
# ============================================================

def ask_ai():
    question = entry.get().strip()
    entry.delete(0, tk.END)

    if not question:
        return

    chat.insert(tk.END, f"\n👤 You: {question}\n\n")
    chat.see(tk.END)

    context = search_context(question)
    answer = generate_answer(question, context)

    chat.insert(tk.END, f"🤖 कृष्ण: {answer}\n\n")
    chat.see(tk.END)

    threading.Thread(target=speak, args=(answer,), daemon=True).start()


def listen_and_ask():
    chat.insert(tk.END, "\n🎤 सुन रहा हूँ...\n")
    chat.see(tk.END)

    text = listen_hindi()

    if text:
        entry.delete(0, tk.END)
        entry.insert(0, text)
        ask_ai()


# ============================================================
#               7. BUTTONS
# ============================================================

btn1 = tk.Button(
    root, text="पूछें", bg="#006600", fg="white",
    font=("Segoe UI", 16), command=ask_ai
)
btn1.pack(pady=5)

btn2 = tk.Button(
    root, text="🎙 बोलकर पूछें", bg="#880000", fg="white",
    font=("Segoe UI", 16),
    command=lambda: threading.Thread(target=listen_and_ask, daemon=True).start()
)
btn2.pack(pady=5)

entry.bind("<Return>", lambda e: ask_ai())

root.mainloop()
