import os
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types
import chromadb

load_dotenv()

CHAT_MODEL = "gemini-3.6-flash"
EMBED_MODEL = "gemini-embedding-001"
BATCH_SIZE = 90

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

chroma = chromadb.PersistentClient(path="chroma_db")
collection = chroma.get_or_create_collection(
    name="notes",
    metadata={"hnsw:space": "cosine"}
)

def call_with_retry(fn, **kwargs):
    for attempt in range(6):
        try:
            return fn(**kwargs)
        except Exception as e:
            msg = str(e)
            if "429" in msg or "503" in msg:
                wait = 60 if "429" in msg else 5 * (attempt + 1)
                print("Temporary error, retrying in", wait, "seconds...")
                time.sleep(wait)
            else:
                raise
    raise RuntimeError("Gave up after 6 attempts")

text = open("notes.txt").read()
chunk_size = 300
overlap = 50

chunks = []
start = 0
while start < len(text):
    chunks.append(text[start:start + chunk_size])
    start += chunk_size - overlap

done = collection.count()
if done < len(chunks):
    print("Resuming from chunk", done, "of", len(chunks))
    for i in range(done, len(chunks), BATCH_SIZE):
        batch = chunks[i:i + BATCH_SIZE]
        r = call_with_retry(client.models.embed_content, model=EMBED_MODEL, contents=batch)
        collection.add(
            ids=[str(i + j) for j in range(len(batch))],
            documents=batch,
            embeddings=[e.values for e in r.embeddings]
        )
        print("Saved", collection.count(), "of", len(chunks))
        if collection.count() < len(chunks):
            time.sleep(62)
else:
    print("Loaded", collection.count(), "chunks from disk")

SYSTEM = "You are a friendly study assistant for a set of course notes. If the user greets you or makes small talk, reply warmly and briefly, and invite them to ask about the notes. For questions about the notes, answer only using the context below. If the context does not contain the answer, politely say you couldn't find that in the notes, and suggest the kinds of topics you can help with (based on the context). Never answer from outside knowledge.\n\n"

while True:
    question = input("You: ")
    if question == "quit":
        break

    q_result = call_with_retry(client.models.embed_content, model=EMBED_MODEL, contents=[question])
    q_vector = q_result.embeddings[0].values

    results = collection.query(query_embeddings=[q_vector], n_results=5)
    print("(used chunks:", results["ids"][0], ")")

    context = "\n\n".join(results["documents"][0])
    response = call_with_retry(
        client.models.generate_content,
        model=CHAT_MODEL,
        contents=question,
        config=types.GenerateContentConfig(system_instruction=SYSTEM + context)
    )
    print("AI:", response.text)
