# Day 018 — Ghostwriter

A language model that learns to write like any text you give it, by counting. Ghostwriter reads Python's whole standard library (4 million characters, already on your computer) in a few seconds and starts writing new "Python": real-looking keywords, indentation, docstrings, and function names that almost exist. Point it at this repository's READMEs instead and it writes project write-ups.

It's a **character n-gram model with Kneser–Ney smoothing**, the kind of language model used before neural networks took over. It's also a good way to see what "predict the next character" really means, and why longer context matters so much.

## Run it

Python 3.11 or newer, no extra packages. Tested on Windows 11 with Python 3.14.5.

```powershell
.venv\Scripts\python -m ghostwriter                     # or just: python -m ghostwriter
```

It learns, reports how well it predicts unseen text, then waits for prompts:

```text
learned 4,189,963 characters in 9.8s; on unseen text it needs 1.71 bits per character
> def parse_
def parse_args(self, path, mode='r', encoding=None):
        """Return the list of the file object for ...
```

| Option | What it does |
| --- | --- |
| `--corpus python` | Python's standard library (default) |
| `--corpus readmes` | Every README in this repository |
| `--corpus D:\some\folder` | Every `.txt` file in a folder |
| `--order 7` | How many characters of context, plus one |
| `--temp 0.7` | Randomness: 0 always picks the likeliest character; above 1 gets wild |
| `--surprise FILE` | Instead of writing, read FILE and list its most surprising lines: typos, odd names and unusual code float to the top |

At the prompt, type `t 1.2` to change the temperature, or press Enter on an empty line for a surprise.

## How it works

**Counting.** For every 6-character context in the training text ("def pa", "return", "    se"), count which character came next. To write, look at the last 6 characters, turn the counts into probabilities and pick one.

**The problem: most contexts are rare.** A 6-character context seen once gives one confident, probably wrong, prediction, and a context never seen gives nothing.

**Kneser–Ney smoothing** blends every context length, from 6 characters down to 0:
- **Discounting.** Take 0.75 off every count and give that probability mass to the next shorter context. Contexts with many different continuations hand down more.
- **Continuation counts.** For shorter contexts, don't count how often a character appears; count *after how many different contexts* it appears. "u" is common, but almost always after "q", so on its own it shouldn't get much probability. A space appears after almost everything, so it should.

**Measuring.** *Bits per character* is the model's average surprise on text it has never seen: −log₂ of the probability it gave the character that actually came next. 8 bits would be a random byte, and lower is better. Every 10th file is held out for testing.

## Results

Trained on 9 out of 10 standard library files, tested on the rest (`python benchmark.py`):

| Model | Bits per character |
| --- | --- |
| zlib (zip), compressing the test text | 2.19 |
| bz2 | 2.10 |
| lzma (xz) | 2.12 |
| 1-gram (no context) | 4.55 |
| 3-gram (2 characters back) | 2.54 |
| 5-gram (4 characters back) | 1.85 |
| 7-gram (6 characters back) | **1.71** |
| 8-gram (7 characters back) | 1.70 |

| Training characters (7-gram) | Bits per character |
| --- | --- |
| 42,000 | 2.84 |
| 840,000 | 2.24 |
| 4.2 million | 1.71 |

- **Prediction is compression.** From 4 characters of context up, the counting model predicts Python better than zip, bz2 and xz can compress it. An arithmetic coder driven by this model would beat them.
- **Context pays off fast, then stops.** Each extra character of context helps a lot up to about 5; after 7 there's no gain, because 8-character contexts are too rare even in 4 million characters.
- **More data keeps helping.** 100× more text takes off over a bit per character. This is the scaling story behind modern language models, in miniature.

`results/samples.md` has samples at three temperatures. At **0.3** the model loops: it keeps choosing the single likeliest character, often a space inside deep indentation, and fills the line with spaces. At **0.7** it writes plausible Python with invented names. At **1.1** it starts mixing in unlikely characters. Temperature is the trade-off between safe and repetitive, and varied and wrong.

### A typo finder for free

A model that predicts text also knows when text is *unlikely*. `--surprise FILE` scores every line by bits per character, using the real code before it as context. On a 12-line file with one misspelled keyword:

```
    8   3.01  retrun result
   12   2.42  print(total([1, 2, 3]))
    1   2.42  import os
    4   2.34  def total(values):
```

The typo comes out on top without the model knowing any Python rules: `retrun` is simply a sequence of characters it has almost never seen. It is not a linter (short lines and rare names also score high), but it's a nice demonstration that prediction, compression and error detection are the same skill.

### Tuning the discount

Kneser–Ney takes a fixed discount from every seen count and gives it to the shorter contexts. 0.75 is the textbook value, from word models. `discount.py` sweeps it for this character model ([table](results/discount.md)):

| Discount | 0.3 | 0.5 | 0.75 (default) | 0.85 | 0.9 | 0.95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bits per character | 1.92 | 1.79 | 1.71 | 1.70 | 1.69 | 1.70 |

Characters want a bigger discount than words. Most 7-character contexts in code are seen only once or twice, so their counts say less than they seem to, and more weight belongs with the shorter, better-estimated contexts. The gain from 0.75 to 0.9 is small (about 1%), so the default stays and the README tables stay comparable; `CharModel(7, discount=0.9)` is there if you want it.

## Tests

```powershell
python -m unittest discover -s tests -v
```

The tests check that every distribution sums to 1, that obvious continuations are learned, that unseen characters keep some probability, that more context helps on repetitive text, that greedy generation is deterministic, and that every 10th document is held out.
