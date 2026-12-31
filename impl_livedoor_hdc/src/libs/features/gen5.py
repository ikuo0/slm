"""Gen5: per-document IDF and an incremental hash of the older prefix."""
import numpy as np

WIDTHS = {f"tfidf{width}": width for width in (1000, 2000, 4000)}


def fit_idf(data, window):
    documents = data["documents"]
    df = np.zeros(data["vocab"], dtype=np.int64)
    for ids in documents.values():
        # Skip the leading BOS padding and the final EOS label.
        df[np.unique(np.asarray(ids[window:-1], dtype=np.int64))] += 1
    return 1.0 + np.log((1 + len(documents)) / (1 + df))


class HashHistory:
    def __init__(self, width, idf, columns=None):
        self.columns = columns
        self.idf = idf
        self.state = np.zeros(width, dtype=np.float64)

    def add(self, token):
        column = token % len(self.state) if self.columns is None else self.columns[token]
        self.state[column] += self.idf[token]

    def row(self):
        # Normalization in process_row is in-place. Never change the running sum.
        return self.state.astype(np.float32)
