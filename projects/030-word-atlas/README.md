# Day 030 — Word Atlas

Every chatbot starts by turning words into lists of numbers. word2vec (Mikolov et al., 2013) was the idea that made that work: read a lot of text, and give words that appear in similar places similar numbers. Word Atlas trains it from scratch on 17 million words of Wikipedia, puts it up against the older approach of simply counting which words appear together, and lets you explore the result as a map.

Type a word and see its neighbourhood; type three words and it solves the analogy.

![Four word neighbourhoods (france, computer, beethoven, running) and two analogies the model solved: france : paris = japan : tokyo, and good : better = bad : worse](assets/preview.png)

## Run it

Python 3.11 or newer, CPU is fine. Tested on Windows 11 with Python 3.14.5.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m wordatlas
```

The trained vectors for the 30,000 most frequent words are in `models/` (6 MB each, word2vec and the counting model). To retrain, `python train.py` downloads text8 (31 MB) into `data/` and trains word2vec on it in about 25 minutes; `python compare.py` reruns the comparison below (about 10 minutes, after `train.py`). After setup, Windows users can also double-click `run.cmd`.

| Input | Action |
| --- | --- |
| A word, then Enter | Map its 24 nearest words |
| Three words, then Enter | Solve the analogy: *man king woman* means "man is to king as woman is to ?" |
| Tab | Switch between word2vec and the counting model |

## How it works

**The text** is text8: the first 100 MB of English Wikipedia, cleaned to lowercase words. It's the standard corpus for small word2vec experiments. Words seen fewer than 5 times are dropped, leaving 71,290.

**word2vec (skip-gram with negative sampling).** Every word has two vectors of 100 numbers: one for when it's the centre word and one for when it's a neighbour. The model slides along the text, and for each centre word and each real neighbour within 5 words it nudges their vectors together, while pushing the centre word away from 5 random "noise" words. Words used in similar contexts end up pointing in similar directions. The details follow the original: a dynamic window, so near neighbours count more; frequent words like "the" randomly skipped (subsampling); noise words drawn in proportion to frequency^0.75. Three passes over the text.

**The rival: counting (PPMI + SVD).** Count how often each pair of words appears within 5 words of each other, with the same distance weighting. Turn the counts into **PMI**, a measure of how much more often a pair appears together than chance would predict, and keep the positive values. Then compress the 30,000 × 30,000 table to 100 numbers per word with a truncated SVD. Levy & Goldberg (2014) proved that word2vec is implicitly factorising a matrix very like this one, so the question is whether the neural network adds anything.

**Analogies** work by arithmetic: for "france is to paris as japan is to ?", take paris − france + japan and find the closest word. **Google's analogy test** asks 19,544 of these, in 14 categories: semantic ones (capitals, currencies, family) and syntactic ones (plurals, tenses, comparatives). As in word2vec's own evaluation tool, only the 30,000 most frequent words are searched, which covers 63% of the questions.

## Results

### What it learned

| Word | Nearest words (word2vec) |
| --- | --- |
| france | belgium, spain, netherlands, vichy, luxembourg, italy, french, paris |
| beethoven | brahms, haydn, mozart, schubert, bach, chopin, fugues, fugal |
| einstein | relativity, gravitation, heisenberg, electrodynamics, quantum, bose, planck |
| computer | computers, hardware, computing, bootstrap, automation, software |
| running | run, ran, runs, workstations, processors, platforms, operating |

- Nobody told it that Beethoven and Brahms are both composers, or that Belgium and Spain are both countries. That came from where the words appear.
- **"running" is two words in one.** Its neighbours are the verb's other forms and also *processors* and *operating*, because Wikipedia talks a lot about running programs. One vector per word has to average all of a word's meanings, which is the limitation later models like BERT removed.
- It solves **france : paris = japan : tokyo**, **good : better = bad : worse** and **big : bigger = small : smaller**, but not the most famous one: man : king = woman : ? gives *marries*, not *queen*. With 17 million words, "king" is mostly about reigns and successions in this text.

On the full analogy test, word2vec gets **33.0%** right ([per category](results/sgns.json)): 74% of nationality adjectives (*france → french*), 58% of common capitals, 49% of family relations, but only 12% of opposites (*possible → impossible*), since a word and its opposite appear in exactly the same contexts.

### Does the neural network beat counting?

([table](results/compare.md); same corpus, 100 dimensions, 5-word window)

| Model | Semantic | Syntactic | Overall |
| --- | ---: | ---: | ---: |
| word2vec, first 3M words | 9.8% | 10.5% | 10.3% |
| Counting (PPMI + SVD), first 3M words | 19.2% | 16.9% | **17.6%** |
| word2vec, all 17M words | **31.2%** | 33.8% | **33.0%** |
| Counting (PPMI + SVD), all 17M words | 26.8% | **35.4%** | 32.5% |

- **On less data, counting wins easily**: 17.6% against 10.3% on 3 million words. The count table sees every co-occurrence exactly, while word2vec has to learn from samples, and three passes over a small text isn't enough.
- **On all the data, they tie overall** (33.0% vs. 32.5%), as Levy & Goldberg's analysis predicts. word2vec is better at meaning (31% vs. 27% on semantic questions) and counting is slightly better at grammar.

### What the window size changes

Counting model, all 17M words:

| Window | Semantic | Syntactic | Overall |
| ---: | ---: | ---: | ---: |
| 2 words | 19.2% | 35.2% | 29.9% |
| 5 words | 26.8% | **35.4%** | **32.5%** |
| 10 words | **28.8%** | 31.6% | 30.7% |

- **A narrow window learns grammar and a wide one learns topic.** Two words either side mostly sees the word's grammatical role (*the ___ of*), which is what plurals and tenses need. Ten words either side sees what a passage is about, which is what capitals and countries need. Five is the best compromise overall, which is why it's word2vec's default.

## Tests

```powershell
.venv\Scripts\python -m unittest discover -s tests -v
```

13 tests: the vocabulary is frequency-sorted and drops rare words, subsampling drops frequent words more often, window pairs are real neighbours within the window with near ones more common, the noise table follows count^0.75, the starting loss is (k + 1)·log 2 for k noise words, as the maths says, co-occurrence weights by distance in both directions, analogy arithmetic solves a hand-built king/queen example, the benchmark skips and counts questions correctly, saved vectors load back, and both word2vec and counting separate two topics in a synthetic text.
