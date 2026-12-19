import os
import json
import time
from dotenv import load_dotenv
from google import genai
import chromadb

load_dotenv()

EMBED_MODEL = "gemini-embedding-001"
TOP_K = 5

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
collection = chromadb.PersistentClient(path="chroma_db").get_collection("notes")
questions = json.load(open("test_questions.json"))

def embed(texts):
    for attempt in range(6):
        try:
            return client.models.embed_content(model=EMBED_MODEL, contents=texts)
        except Exception as e:
            if "429" in str(e) or "503" in str(e):
                print("Temporary error, waiting 30 seconds...")
                time.sleep(30)
            else:
                raise
    raise RuntimeError("Gave up")

r = embed([q["question"] for q in questions])
vectors = [e.values for e in r.embeddings]

results = collection.query(query_embeddings=vectors, n_results=TOP_K)

hits = 0
for i, q in enumerate(questions):
    retrieved = " ".join(results["documents"][i]).lower()
    found = q["key_phrase"].lower() in retrieved
    hits += found
    print("PASS" if found else "FAIL", "|", q["question"])

print()
print("Score:", hits, "out of", len(questions))
