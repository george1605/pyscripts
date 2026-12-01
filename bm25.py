import numpy as np
from collections import Counter
from abc import ABC

class Tokenizer:
    def __init__(self, func):
        self.func = func

    def __call__(self, *args, **kwds) -> list:
        return self.func(args[0])

stop_words = ["is", "of", "on", "not", ".", ","] # or import them from somewhere

def default_tokenizer(doc: str):
    splitted = doc.split()
    return [word for word in splitted if word not in stop_words]

class Document(ABC):
    title: str = None
    body: str = None
    tokenizer: Tokenizer = Tokenizer(default_tokenizer)
    tokenized: list[str] = []
    freqs: Counter = Counter()

    def __init__(self, title: str, body: str):
        self.title = title
        self.body = body

    def set_tokenizer(self, tokenizer: Tokenizer):
        self.tokenizer = tokenizer

    def get_tokenized(self):
        if self.tokenized == []:
            self.tokenized = self.tokenizer(self.body)
        return self.tokenized

    # For BM25 algorithm
    def get_length(self):
        if self.tokenized == []:
            self.tokenized = self.tokenizer(self.body)
        return len(self.tokenized)
    
    def compute_freqs(self):
        if self.freqs == Counter():
            self.freqs = Counter(self.get_tokenized())
        return self.freqs

    @staticmethod
    def from_file(path: str):
        with open(path, 'r') as f:
            lines = f.readlines()
            title = lines[0].strip()
            body = " ".join([line.strip() for line in lines[1:]])
            return Document(title, body)

class Corpus:
    docs = []
    avgdl: float = 0
    df: dict[str, float] = {}

    def __init__(self, docs: list[Document] = []):
        self.docs = docs

    def add_doc(self, doc: Document):
        self.docs.append(doc)

    def get_by_title(self, title: str) -> list[Document]:
        return [doc for doc in self.docs if doc.title == title]
    
    def get_by_index(self, index: int) -> Document:
        return self.docs[index]

    def get_average_length(self) -> float:
        if self.avgdl != 0:
            return self.avgdl
        
        self.avgdl = float(sum([doc.get_length() for doc in self.docs])) / len(self.docs)
        return self.avgdl
    
    def precompute(self):
        self.lengths = [doc.get_length() for doc in self.docs]
        self.df = { word: idf(self, word) for word in set(word for doc in self.docs for word in doc.get_tokenized()) }

    def precompute_everything(self):
        self.precompute()
        for doc in self.docs:
            doc.compute_freqs()

    @staticmethod
    def from_files(paths: list[str]):
        docs = [Document.from_file(path) for path in paths]
        return Corpus(docs)

def idf(corpus: Corpus, word: str):
    count = 0
    for doc in corpus.docs:
        if word in doc.get_tokenized():
            count = count + 1
    N = len(corpus.docs)
    return np.log(1 + (N - count + 0.5) / (count + 0.5))

def freq(word: str, doc: Document):
    filtered = list(filter(lambda x: word == x, doc.get_tokenized()))
    return len(filtered)
    
def bm25(doc: Document, corpus: Corpus, query: list[str], k1: float = 1.2, b: float = 0.75):
    total = 0
    for qi in query:
        computed = corpus.df[qi] * doc.freqs[qi] * (k1 + 1) / (doc.freqs[qi] + k1 * (1 - b + b * doc.get_length() / corpus.get_average_length()))
        total = total + computed
    return total

def bm25_corpus(corpus: Corpus, doc_id: int, query: list[str], k1: float = 1.2, b: float = 0.75):
    return bm25(corpus.get_by_index(doc_id), corpus, query, k1, b)

def adjust_bm25plus(computed_bm25: float, doc: Document, corpus: Corpus, query: list[str], delta: float = 1.0):
    total = 0
    for qi in query:
        total = total + corpus.df[qi] * (1 if qi in doc.freqs[qi] > 0 else 0) * delta
    return computed_bm25 + total

def main():
    doc = Document("My smth", "cool cool cool x y")
    
    corpus = Corpus()
    corpus.add_doc(doc)
    corpus.precompute_everything()
    
    # check to get by title
    retrieved = corpus.get_by_title("My smth")[0]
    print(retrieved.title, retrieved.body)
    print(retrieved.get_length())
    print(bm25_corpus(corpus, 0, ["cool", "x"]))
    print(bm25_corpus(corpus, 0, ["y"]))

if __name__ == '__main__':
    main()