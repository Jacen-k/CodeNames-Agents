# Run once on your own machine: python prepare_vectors.py path/to/examples/wordlist.txt
import sys
import numpy as np
import nltk
import gensim.downloader as api
from gensim.models import KeyedVectors
from nltk.corpus import words as nltk_words

nltk.download('words')

english_words = set(w.lower() for w in nltk_words.words())
 
full = api.load("glove-wiki-gigaword-100")  # 400,000 lowercase words

board = [w.strip().lower().replace(" ", "_") for w in open(sys.argv[1]) if w.strip()]
 
words = [w for w in full.index_to_key[:50_000] if w.isascii() and w.isalpha() and w.lower() in english_words]
seen = set(words)
vecs = [full[w] for w in words]
 
for w in board:  # all 400 board words must be present, including ice_cream etc.
    if w in seen:
        continue
    parts = [w] if w in full.key_to_index else w.split("_")
    if not all(p in full.key_to_index for p in parts):
        print("NO VECTOR FOR", w)
        continue
    words.append(w)
    vecs.append(np.mean([full[p] for p in parts], axis=0))
    seen.add(w)
 
small = KeyedVectors(vector_size=full.vector_size)
small.add_vectors(words, np.array(vecs, dtype=np.float32))
small.save("vectors.kv")
print(len(words), "words saved")
