import tkinter as tk
from tkinter import scrolledtext
import threading
import queue

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from llama_cpp import Llama
from piper.voice import PiperVoice
import sounddevice as sd
import numpy as np

# ============== SPEAKER (ROHAN) ==============
speech_queue = queue.Queue()

def speaker_worker():
    print("Loading Rohan voice...")
    voice = PiperVoice.load("piper/hi_IN-rohan-medium.onnx")   # ← WILL WORK NOW
    print("Rohan voice loaded successfully!")
    while True:
        text = speech_queue.get()
        if text is None: break
        try:
            audio = voice.synthesize(text)
            audio_int16 = (audio * 32767).astype(np.int16)
            sd.play(audio_int16, samplerate=22050)
            sd.wait()
        except Exception as e:
            print("Speak error:", e)
        speech_queue.task_done()

threading.Thread(target=speaker_worker, daemon=True).start()

def speak(text):
    speech_queue.put(text)

# ============== LOAD GITA ==============
with open("Bhagavad Gita.txt", "r", encoding="utf-8", errors="ignore") as f:
    raw = f.read()
chunks = [c.strip() for c in raw.split("\n\n") if c.strip()]
embedder = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = embedder.encode(chunks)

# ============== LOAD LLM ==============
print("Loading Krishna model...")
llm = Llama("Llama-3.2-3B-Instruct-Q4_0.gguf", n_ctx=4096, n_threads=8, n_gpu_layers=35, verbose=False)
print("Krishna ready!")

# ============== GUI ==============
root = tk.Tk()
root.title("Krishna Speaks – Rohan Voice")
root.geometry("1000x700")
root.configure(bg="#0a1a0a")

tk.Label(root, text="श्रीमद् भगवद्गीता", font=("Arial", 36, "bold"), fg="#FFD700", bg="#001a00").pack(pady=20)

chat = scrolledtext.ScrolledText(root, bg="#001a00", fg="#00ffaa", font=("Consolas", 14), wrap=tk.WORD)
chat.pack(padx=30, pady=10, fill=tk.BOTH, expand=True)

entry = tk.Entry(root, font=("Arial", 18), bg="#003322", fg="white")
entry.pack(padx=30, pady=10, fill=tk.X, ipady=12)
entry.insert(0, "What is karma?")

def ask():
    q = entry.get().strip()
    if not q: return
    entry.delete(0, tk.END)
    chat.insert(tk.END, f"You: {q}\n\n")
    chat.see(tk.END)

    def reply():
        scores = cosine_similarity(embedder.encode([q]), embeddings)[0]
        top3 = scores.argsort()[-3:][::-1]
        context = "\n\n".join(chunks[i] for i in top3)

        prompt = f"""You are Lord Krishna. Answer only in pure Hindi.

Context:
{context}

Question: {q}

Krishna's answer:"""

        result = llm(prompt, max_tokens=300, temperature=0.7)["choices"][0]["text"].strip()
        chat.insert(tk.END, f"कृष्ण: {result}\n\n")
        chat.see(tk.END)
        speak(result)

    threading.Thread(target=reply, daemon=True).start()

tk.Button(root, text="Ask Krishna", command=ask, font=("Arial", 18), bg="#006400", fg="gold").pack(pady=10)
entry.bind("<Return>", lambda e: ask())
root.mainloop()