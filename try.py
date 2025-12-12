with open("Bhagavad Gita.txt", "r", encoding="utf-8") as f:
    text = f.read()

#Split text into chunks
chunks = text.split("\n\n")   # split by paragraphs

#Ask a question & search best matching paragraph
def answer_question(question):
    question = question.lower()
    best_match = ""
    best_score = 0

    for para in chunks:
        score = 0
        for word in question.split():
            if word in para.lower():
                score += 1

        if score > best_score:
            best_score = score
            best_match = para

    if best_match.strip() == "":
        return "No relevant answer found in the text."

    return best_match

#Use it like this
while True:
    q = input("\nAsk anything about Bhagavad Gita: ")

    if q.lower() in ["exit", "quit"]:
        break

    print("\nAnswer:\n")
    print(answer_question(q))
