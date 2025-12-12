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

# ====================== SPEAKER QUEUE (Never skips speech again) ======================
speak_queue = queue.Queue()

def speaker_thread():
    # Load voice inside the thread (safe)
    voice = PiperVoice.load("hi_IN-rohan-medium.onnx")  # ← This will now work!
    while True:
        text = speak_queue.get()
        if text is None:
            break
        try:
            audio = voice.synthesize(text)
            audio_int16 = (audio * 32767).astype(np.int16)
            sd.play(audio_int16, samplerate=22050)
            sd.wait()  # Waits for current speech to finish
        except Exception as e:
            print("Audio error:", e)
        speak_queue.task_done()

threading.Thread(target=speaker_thread, daemon=True).start()

def speak(text):
    speak_queue.put(text)

# ====================== LOAD GITA & EMBEDDINGS ======================
with open("Bhagavad Gita.txt", "r", encoding="utf-8") as f:
    raw = f.read()
chunks = [c.strip() for c in raw.split("\n\n") if c.strip() and len(c.strip()) > 20]

embedder = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = embedder.encode(chunks)

# ====================== LOAD YOUR 3B MODEL ======================
print("Krishna waking up... (20–40 seconds first time)")
llm = Llama(
    model_path="Llama-3.2-3B-Instruct-Q4_0.gguf",
    n_ctx=4096,
    n_threads=8,
    n_gpu_layers=35,  # set to 0 if no GPU
    verbose=False
)
print("Krishna is ready!")

# ====================== GUI ======================
root = tk.Tk()
root.title("Bhagavad Gita AI – Rohan Voice (Hindi)")
root.geometry("1000x800")
root.configure(bg="#0a1a1a")

tk.Label(root, text="श्रीमद् भगवद्गीता", font=("Arial", 36, "bold"), fg="#FFD700", bg="#001a00").pack(pady=20)
tk.Label(root, text="Ask in English → Krishna answers in pure Hindi (Rohan voice)",
         font=("Arial", 14), fg="#00ffaa", bg="#0a1a1a").pack()

chat = scrolledtext.ScrolledText(root, bg="#001a00", fg="#00ffaa", font=("Consolas", 14), wrap=tk.WORD)
chat.pack(padx=30, pady=20, fill=tk.BOTH, expand=True)

entry = tk.Entry(root, font=("Arial", 18), bg="#003322", fg="white")
entry.pack(padx=30, pady=10, fill=tk.X, ipady=12)
entry.insert(0, "What is the purpose of life?")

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

        prompt = f"""You are Lord Krishna. Answer only in pure, beautiful Hindi.

Context:
{context}

Question: {q}

Krishna's answer:"""

        resp = llm(prompt, max_tokens=300, temperature=0.7)
        answer = resp["choices"][0]["text"].strip()

        chat.insert(tk.END, f"कृष्ण: {answer}\n\n")
        chat.see(tk.END)
        speak(answer)  # Rohan will speak every time

    threading.Thread(target=reply, daemon=True).start()

tk.Button(root, text="Ask Krishna", font=("Arial", 18, "bold"), bg="#006400", fg="gold", command=ask).pack(pady=15)
entry.bind("<Return>", lambda e: ask())

root.mainloop()