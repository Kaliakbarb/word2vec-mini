"""Skip-gram word2vec with negative sampling, in numpy."""
import numpy as np


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def build_vocab(tokens, min_count=2):
    counts = {}
    for t in tokens:
        counts[t] = counts.get(t, 0) + 1
    vocab = sorted(w for w, c in counts.items() if c >= min_count)
    w2i = {w: i for i, w in enumerate(vocab)}
    return vocab, w2i, counts


def training_pairs(tokens, w2i, window=2, rng=None):
    ids = [w2i[t] for t in tokens if t in w2i]
    pairs = []
    for i, center in enumerate(ids):
        span = rng.integers(1, window + 1) if rng is not None else window
        for j in range(max(0, i - span), min(len(ids), i + span + 1)):
            if j != i:
                pairs.append((center, ids[j]))
    return pairs


class SkipGram:
    def __init__(self, vocab_size, dim=32, seed=0):
        rng = np.random.default_rng(seed)
        self.W_in = rng.normal(0, 0.1, (vocab_size, dim))   # center-word vectors
        self.W_out = rng.normal(0, 0.1, (vocab_size, dim))  # context-word vectors

    def step(self, center, context, negatives, lr):
        """One (center, context) pair against k negative samples."""
        v = self.W_in[center]
        loss = 0.0
        grad_v = np.zeros_like(v)
        for word, label in [(context, 1.0)] + [(n, 0.0) for n in negatives]:
            u = self.W_out[word]
            p = sigmoid(v @ u)
            loss -= np.log(p + 1e-10) if label else np.log(1 - p + 1e-10)
            g = p - label
            grad_v += g * u
            self.W_out[word] -= lr * g * v
        self.W_in[center] -= lr * grad_v
        return loss

    def nearest(self, w2i, vocab, word, k=5):
        W = self.W_in / (np.linalg.norm(self.W_in, axis=1, keepdims=True) + 1e-10)
        sims = W @ W[w2i[word]]
        order = np.argsort(-sims)
        return [(vocab[i], float(sims[i])) for i in order if vocab[i] != word][:k]


def negative_table(counts, vocab, w2i, power=0.75):
    freqs = np.array([counts[w] for w in vocab], dtype=float) ** power
    return freqs / freqs.sum()


def train(tokens, dim=32, window=2, epochs=30, k_neg=5, lr=0.05, seed=0):
    rng = np.random.default_rng(seed)
    vocab, w2i, counts = build_vocab(tokens)
    model = SkipGram(len(vocab), dim, seed)
    probs = negative_table(counts, vocab, w2i)

    for epoch in range(epochs):
        pairs = training_pairs(tokens, w2i, window, rng)
        rng.shuffle(pairs)
        total = 0.0
        for center, context in pairs:
            negatives = rng.choice(len(vocab), size=k_neg, p=probs)
            total += model.step(center, context, negatives, lr)
        if epoch % 5 == 0 or epoch == epochs - 1:
            print(f"epoch {epoch:2d}  avg loss {total / len(pairs):.4f}")
    return model, vocab, w2i
