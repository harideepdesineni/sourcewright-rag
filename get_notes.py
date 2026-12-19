import requests

titles = [
    "Array (data structure)", "Linked list", "Stack (abstract data type)",
    "Queue (abstract data type)", "Hash table", "Binary search tree",
    "Merge sort", "Quicksort",
]

all_text = ""
for t in titles:
    r = requests.get(
        "https://en.wikipedia.org/w/api.php",
        params={"action": "query", "prop": "extracts", "explaintext": 1,
                "titles": t, "format": "json", "redirects": 1},
        headers={"User-Agent": "Sourcewright/1.0 (https://github.com/harideepdesineni/sourcewright-rag)"},
    )
    page = list(r.json()["query"]["pages"].values())[0]
    all_text += page["title"] + "\n" + page.get("extract", "") + "\n\n"

open("notes.txt", "w").write(all_text)
print("Saved", len(all_text), "characters")
