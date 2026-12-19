import os, sys, json, time
from dotenv import load_dotenv
from google import genai
import chromadb

load_dotenv()
EMBED_MODEL = "gemini-embedding-001"
BATCH_SIZE = 90

chunk_size = int(sys.argv[1])
overlap = int(sys.argv[2])

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
collection = chromadb.PersistentClient(path=f"chroma_{chunk_size}_{overlap}").get_or_create_collection(
    name="notes", metadata={"hnsw:space": "cosine"}
)

def embed(texts):
    for attempt in range(6):
        try:
            return client.models.embed_content(model=EMBED_MODEL, contents=texts)
        except Exception as e:
            if "429" in str(e) or "503" in str(e):
                print("Temporary error, waiting 60 seconds...")
                time.sleep(60)
            else:
                raise
    raise RuntimeError("Gave up")

text = open("notes.txt").read()
chunks = []
start = 0
while start < len(text):
    chunks.append(text[start:start + chunk_size])
    start += chunk_size - overlap

for i in range(collection.count(), len(chunks), BATCH_SIZE):
    batch = chunks[i:i + BATCH_SIZE]
    r = embed(batch)
    collection.add(
        ids=[str(i + j) for j in range(len(batch))],
        documents=batch,
        embeddings=[e.values for e in r.embeddings]
    )
    print("Saved", collection.count(), "of", len(chunks))
    if collection.count() < len(chunks):
        time.sleep(62)

questions = json.load(open("test_questions.json"))
vectors = [e.values for e in embed([q["question"] for q in questions]).embeddings]

print()
print("chunk_size", chunk_size, "overlap", overlap, "->", len(chunks), "chunks")
for k in [3, 5, 10]:
    results = collection.query(query_embeddings=vectors, n_results=k)
    hits = 0
    for i, q in enumerate(questions):
        if q["key_phrase"].lower() in " ".join(results["documents"][i]).lower():
            hits += 1
    print("top-k", k, ":", hits, "/", len(questions))
