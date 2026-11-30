import numpy as np

class Tokenizer:
    def __init__(self, func):
        self.func = func

    def __call__(self, *args, **kwds) -> list:
        return self.func(args[0])

stop_words = ["is", "of", "on", "not", ".", ","] # or import them from somewhere

def default_tokenizer(doc: str):
    splitted = doc.split()
    return [word for word in splitted if word not in stop_words]

class Document:
    title: str = None
    body: str = None
    tokenizer: Tokenizer = Tokenizer(default_tokenizer)
    tokenized: list[str] = []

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

class Corpus:
    docs = []
    def __init__(self, docs: list[Document] = []):
        self.docs = docs

    def add_doc(self, doc: Document):
        self.docs.append(doc)

    def get_by_title(self, title: str) -> list[Document]:
        return [doc for doc in self.docs if doc.title == title]
    
    def get_by_index(self, index: int) -> Document:
        return self.docs[index]

    def get_average_length(self) -> float:
        return float(sum([doc.get_length() for doc in self.docs])) / len(self.docs)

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
    
def bm25(doc: Document, corpus: Corpus, query: list[str], avgdl: float, k1: float = 1.2, b: float = 0.75):
    total = 0
    for qi in query:
        computed = idf(corpus, qi) * freq(qi, doc) * (k1 + 1) / (freq(qi, doc) + k1 * (1 - b + b * doc.get_length() / avgdl))
        total = total + computed
    return total

def bm25_corpus(corpus: Corpus, doc_id: int, query: list[str], k1: float = 1.2, b: float = 0.75):
    return bm25(corpus.get_by_index(doc_id), corpus, query, corpus.get_average_length(), k1, b)

def main():
    doc = Document("My smth", "cool cool cool x y")
    corpus = Corpus()
    corpus.add_doc(doc)
    
    # check to get by title
    retrieved = corpus.get_by_title("My smth")[0]
    print(retrieved.title, retrieved.body)
    print(retrieved.get_length())
    print(bm25_corpus(corpus, 0, "cool x"))
    print(bm25_corpus(corpus, 0, "y"))

if __name__ == '__main__':
    main()