import os, sys, json
from dotenv import load_dotenv
from google import genai
import chromadb

load_dotenv()
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
collection = chromadb.PersistentClient(path="chroma_db").get_collection("notes")

q = json.load(open("test_questions.json"))[int(sys.argv[1]) - 1]
question, phrase = q["question"], q["key_phrase"].lower()
print("Question:", question)
print("Phrase:", phrase)

everything = collection.get()
holders = [i for i, d in zip(everything["ids"], everything["documents"]) if phrase in d.lower()]
print("Chunks containing the whole phrase:", holders)

v = client.models.embed_content(model="gemini-embedding-001", contents=[question]).embeddings[0].values
ranking = collection.query(query_embeddings=[v], n_results=collection.count())["ids"][0]
for h in holders:
    print("Chunk", h, "ranked", ranking.index(h) + 1, "of", len(ranking))
