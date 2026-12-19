import os
import time
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types
import chromadb

load_dotenv()

CHAT_MODEL = "gemini-3.6-flash"
EMBED_MODEL = "gemini-embedding-001"
TOP_K = 5

SYSTEM = "You are a friendly study assistant for a set of course notes. If the user greets you or makes small talk, reply warmly and briefly, and invite them to ask about the notes. For questions about the notes, answer only using the context below. If the context does not contain the answer, politely say you couldn't find that in the notes, and suggest the kinds of topics you can help with (based on the context). Never answer from outside knowledge.\n\n"

st.set_page_config(page_title="Sourcewright", page_icon="🧭")

@st.cache_resource
def load_resources():
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    collection = chromadb.PersistentClient(path="chroma_db").get_collection("notes")
    return client, collection

def call_with_retry(fn, **kwargs):
    for attempt in range(6):
        try:
            return fn(**kwargs)
        except Exception as e:
            msg = str(e)
            if "429" in msg or "503" in msg:
                time.sleep(60 if "429" in msg else 5 * (attempt + 1))
            else:
                raise
    raise RuntimeError("Gave up after 6 attempts")

client, collection = load_resources()

st.title("Sourcewright")
st.caption("Retrieval-augmented QA over 8 Wikipedia articles on data structures and algorithms")

question = st.chat_input("Ask about arrays, hash tables, quicksort...")

if question:
    with st.chat_message("user"):
        st.write(question)

    with st.spinner("Searching the notes..."):
        q = call_with_retry(client.models.embed_content, model=EMBED_MODEL, contents=[question])
        results = collection.query(query_embeddings=[q.embeddings[0].values], n_results=TOP_K)
        ids = results["ids"][0]
        chunks = results["documents"][0]
        distances = results["distances"][0]
        response = call_with_retry(
            client.models.generate_content,
            model=CHAT_MODEL,
            contents=question,
            config=types.GenerateContentConfig(system_instruction=SYSTEM + "\n\n".join(chunks)),
        )

    with st.chat_message("assistant"):
        st.write(response.text)
        with st.expander("Sources used (" + str(TOP_K) + " chunks)"):
            for rank, (cid, dist, text) in enumerate(zip(ids, distances, chunks), 1):
                st.markdown("**" + str(rank) + ". chunk " + cid + "** (distance " + format(dist, ".3f") + ")")
                st.text(text)
