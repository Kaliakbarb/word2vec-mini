from corpus import generate
from word2vec import train


def main():
    tokens = generate()
    print(f"corpus: {len(tokens)} tokens")
    model, vocab, w2i = train(tokens, dim=24, epochs=25)

    print("\nnearest neighbours (cosine):")
    for word in ["cat", "red", "bread", "steppe"]:
        nn = model.nearest(w2i, vocab, word, k=4)
        pretty = ", ".join(f"{w} {s:.2f}" for w, s in nn)
        print(f"  {word:>7} -> {pretty}")


if __name__ == "__main__":
    main()
