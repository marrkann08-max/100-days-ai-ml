# word2vec vs. counting

Accuracy on Google's analogy questions (3CosAdd over the 30,000 most frequent words; questions with a rarer word are skipped, coverage 62.8%). All models 100-dimensional.

## Data size (5-word window)

| Model | Semantic | Syntactic | Overall |
| --- | ---: | ---: | ---: |
| SGNS, 3M words | 9.8% | 10.5% | 10.3% |
| PPMI + SVD, 3M words | 19.2% | 16.9% | 17.6% |
| SGNS, 17M words | 31.2% | 33.8% | 33.0% |
| PPMI + SVD, 17M words | 26.8% | 35.4% | 32.5% |

## Context window (PPMI + SVD, 17M words)

| Window | Semantic | Syntactic | Overall |
| ---: | ---: | ---: | ---: |
| 2 | 19.2% | 35.2% | 29.9% |
| 5 | 26.8% | 35.4% | 32.5% |
| 10 | 28.8% | 31.6% | 30.7% |
