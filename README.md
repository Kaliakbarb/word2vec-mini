# word2vec-mini

Skip-gram word2vec with negative sampling, implemented from the paper
in ~100 lines of numpy. Trained on a synthetic corpus with planted
semantic clusters (animals / colors / foods / places), it recovers
the clusters from co-occurrence alone:

```
nearest neighbours (cosine):
    cat -> horse 0.94, wolf 0.91, eagle 0.91, sheep 0.89
    red -> green 0.84, white 0.79, black 0.78, blue 0.77
  bread -> meat 0.91, milk 0.91, tea 0.87, apple 0.86
 steppe -> city 0.91, river 0.89, village 0.85, mountain 0.84
```

    pip install numpy
    python demo.py

## How it works

- two embedding matrices (center / context), dot product + sigmoid
- each positive (center, context) pair is trained against k=5
  negatives drawn from the unigram distribution raised to the 3/4
  power, exactly as in Mikolov et al.
- dynamic window sizing: the effective window for every center word
  is sampled uniformly from 1..window, which downweights distant
  context words for free
- the corpus generator (`corpus.py`) exists so a tiny model has real
  structure to find - swap in any tokenized text instead
