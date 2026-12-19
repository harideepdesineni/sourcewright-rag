# Sourcewright

**A retrieval-augmented QA system with a measured evaluation suite.**

Sourcewright answers questions about data structures and algorithms using only the text of 8 Wikipedia articles. Every answer comes with the source chunks it was built from, so you can check each claim. The project also includes a 20-question test set that measures how often retrieval finds the right passage, which is how I chose its settings.

![Sourcewright screenshot](screenshot.png)

## How it works

    Wikipedia (8 articles) -> notes.txt -> 862 chunks -> embeddings -> ChromaDB
    Question -> embedding -> top 5 similar chunks -> Gemini -> answer + sources

1. **Chunking:** the text is split into 300-character chunks with 50 characters of overlap.
2. **Embedding:** each chunk becomes a 3072-number vector using `gemini-embedding-001`.
3. **Storage:** vectors are saved on disk in ChromaDB, using cosine similarity.
4. **Retrieval:** the question is embedded the same way, and the 5 closest chunks are returned.
5. **Generation:** only those 5 chunks (not the whole document) go to Gemini, with an instruction to answer from them alone.

Sending 5 chunks instead of the whole corpus keeps the cost per question roughly constant as the document set grows.

## Results

I wrote 20 questions across the 8 articles. Each has a key phrase taken from the sentence that answers it. Retrieval counts as correct if that phrase appears in the retrieved chunks.

| Chunks retrieved (top-k) | Questions passed | Accuracy |
|---|---|---|
| 3 | 14 / 20 | 70% |
| 5 | 18 / 20 | 90% |
| 10 | 19 / 20 | 95% |

**Choice: top-k = 5.** Going from 3 to 5 added four correct questions. Going from 5 to 10 added only one, while doubling the text sent to the model, so 5 was the better balance of accuracy and cost.

### Failure analysis

Two questions still fail at top-k 5, and `diagnose.py` shows why:

- **"Why can you read an array element by index so quickly?"** The answering chunk ranked **12th of 862**. The question asks about speed, but the passage explains an address formula and never mentions speed. Higher-ranked chunks talked about fast access in general, so they won. The question passes at top-k 15.
- **"What is the time complexity of merge sort?"** The answering chunk ranked **9th of 862**, behind other chunks about merge sort performance. It passes at top-k 10.

In both cases the right text was found but outranked by chunks on similar topics. Because the model only sees what retrieval returns, the live answers were weaker or narrower on these questions.

### Fixing the test set

My first key phrases were too common in the text (for example "stable" and "median" appeared 15+ times), so some questions passed too easily. I replaced six phrases with distinctive sentence fragments, and accuracy at top-k 5 dropped from 95% to 85% before one more phrase fix brought it to 90%. One failure turned out to be a badly chosen test phrase (a rare pivot scheme instead of the general answer), not a retrieval error.

## Limitations

- **Small test set:** with 20 questions, each one is worth 5 percentage points, so small differences are not meaningful.
- **The metric tests retrieval, not answers:** a PASS means the key phrase was retrieved, not that Gemini wrote a correct answer. A chunk can answer a question well without containing my chosen phrase, so some FAILs are stricter than needed.
- **Loosely related text:** the model sometimes includes details from retrieved chunks that only partly relate to the question.
- **No conversation memory:** each question is answered independently.
- **Free-tier limits:** embedding 862 chunks takes about 10 minutes because of Gemini's rate limit. The scripts retry on 429 and 503 errors, and embedding resumes where it stopped.

## Run it yourself

Requires Python 3.9+ and a free Gemini API key from https://aistudio.google.com

    git clone https://github.com/harideepdesineni/sourcewright-rag.git
    cd sourcewright-rag
    pip3 install -r requirements.txt
    cp .env.example .env

Open `.env` and replace `your_key_here` with your key. Then:

    python3 get_notes.py      # downloads the Wikipedia articles into notes.txt
    python3 rag_chroma.py     # builds the database (about 10 minutes), then opens a chat loop
    python3 evaluate.py       # prints the retrieval score
    streamlit run app.py      # web interface with source chunks

Run `rag_chroma.py` once before `app.py` so the database exists. To test another top-k, change `TOP_K` at the top of `evaluate.py`. Model names are set at the top of each script, in case Google renames them.

## Files

| File | Purpose |
|---|---|
| `get_notes.py` | downloads the 8 Wikipedia articles into `notes.txt` |
| `rag_chroma.py` | chunks, embeds, stores, and answers questions in the terminal |
| `app.py` | Streamlit web interface showing answers and source chunks |
| `test_questions.json` | 20 questions with key phrases |
| `check_questions.py` | checks that every key phrase exists in the notes and counts matches |
| `evaluate.py` | scores retrieval on the test set |
| `diagnose.py` | shows where the answering chunk ranks for one question |
| `experiment.py` | builds a separate database for other chunk sizes and scores it |

## Data

Text comes from English Wikipedia (Array, Linked list, Stack, Queue, Hash table, Binary search tree, Merge sort, Quicksort), fetched through the Wikipedia API. Wikipedia text is licensed under CC BY-SA 4.0. `notes.txt` is not included in this repository, and `get_notes.py` recreates it.

## Built with

Python, Google Gemini API (`gemini-embedding-001` for embeddings, `gemini-3.6-flash` for answers), ChromaDB, Streamlit.

## Author

Harideep Desineni, https://github.com/harideepdesineni
