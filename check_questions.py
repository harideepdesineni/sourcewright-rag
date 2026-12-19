import json

notes = open("notes.txt").read().lower()
questions = json.load(open("test_questions.json"))

for i, q in enumerate(questions, 1):
    count = notes.count(q["key_phrase"].lower())
    status = "MISSING" if count == 0 else "ok"
    print(i, status, "| appears", count, "times |", q["key_phrase"])
