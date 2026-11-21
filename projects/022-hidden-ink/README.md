# Day 022 — Hidden Ink

Hide a message inside a picture so no one can see it, then build the detective that tries to catch it. Each colour value in an image is 8 bits, and changing the last one shifts the colour by 1 out of 255. That's invisible, and a 256 × 256 photo has room for 24 KB of text in those last bits.

Hidden Ink is both sides of that game:
- **The hider**: least-significant-bit steganography, with a password that shuffles where the bits go and two ways of writing them.
- **The detectives**: the classic **chi-square attack**, and a **learned detector**, a logistic regression written from scratch, trained on noise statistics that hiding leaves behind.

![A message hidden in half the image's capacity: no visible change, but the pattern of last bits is replaced](assets/preview.png)

## Run it

Python 3.11 or newer. Tested on Windows 11 with Python 3.14.5.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m hiddenink hide photo.png "meet at the old library at nine" secret.png --password owl
.venv\Scripts\python -m hiddenink reveal secret.png --password owl
.venv\Scripts\python -m hiddenink check secret.png

# any file, not just text
.venv\Scripts\python -m hiddenink hide photo.png --file notes.pdf secret.png --password owl
.venv\Scripts\python -m hiddenink reveal secret.png --password owl --out notes.pdf
```

A 1000 × 750 photo holds about 280 KB.

Save as **PNG**: JPEG compression rewrites the last bits and destroys the message, so `hide` refuses `.jpg`. Run `python benchmark.py` once to train the learned detector that `check` uses.

## How it works

### Hiding

1. The message is **encrypted** with the password (XOR with a SHA-256 keystream) and gets a 4-byte **HMAC tag**. Then a 32-bit length header goes in front, and all of it becomes a stream of bits.
2. The password seeds a shuffle of all the colour values in the image, and the bits go into the last bit of the first *n* values in that order. Without the password, you don't know where to look.
3. Two ways to write a bit:
   - **replace**: set the last bit to the message bit. The classic method.
   - **match** (±1 embedding): if the last bit is already right, leave it; if not, add or subtract 1 at random. Same capacity, same invisibility.

Why encrypt as well as shuffle? In the first version the password only decided *where* the bits went; the bits themselves were the plain message. Anyone who guessed the order, or tried a few likely passwords, read it directly, and a wrong password "revealed" random garbage instead of saying nothing was there. Now a wrong password fails the tag check and `reveal` says **no message found**, and the stored bits look random even with the right order. Encryption also helps against detection a little: the embedded bits are uniformly random, which is what the detectors below already assume.

### Detecting

**Chi-square attack** (Westfeld & Pfitzmann, 1999). Look at pairs of colour values: 100 and 101, 102 and 103, and so on. In a natural image, one value in a pair is usually more common than the other. Replacing last bits with random message bits moves pixels between the two halves of their pair until the pair is evenly split. The test measures how suspiciously even the pairs are.

**Learned detector.** Predict each pixel from its four neighbours and keep what's left over (a high-pass *residual*). Image content mostly cancels out, and the hidden noise is what remains. From the residual and the bit planes, compute 66 statistics per image: residual histogram, how often neighbours match exactly, how often neighbouring last bits agree, and pair evenness per channel. A logistic regression learns which combination gives a hidden message away.

## Results

AUC is the chance a detector scores a random stego image above a random clean one: 0.5 is guessing, 1.0 is perfect. Each setting was trained on 300 image pairs and tested on 150 others (`python benchmark.py`):

| Hiding method | Payload (of capacity) | Chi-square test | Learned detector |
| --- | --- | --- | --- |
| replace | 100% | 0.96 | **0.99** |
| replace | 50% | 0.81 | **0.94** |
| replace | 20% | 0.61 | 0.61 |
| replace | 5% | 0.53 | 0.51 |
| match | 100% | 0.45 | **0.67** |
| match | 50% | 0.50 | 0.51 |
| match | 20% | 0.51 | 0.49 |
| match | 5% | 0.50 | 0.50 |

- **Replacing bits leaves fingerprints.** At half capacity, the learned detector catches it with 0.94 AUC, well ahead of the chi-square test, because it combines many weak clues.
- **±1 matching defeats the chi-square test completely.** It never evens out value pairs, so that test is blind (AUC ≈ 0.5). The learned detector only gets a weak hint at full capacity.
- **Small messages are nearly undetectable here.** At 5% of capacity, about a page of text in a small image, both detectors are guessing. One honest caveat: the test images are generated in code and include simulated sensor noise, which already makes their last bits fairly random. Real camera photos, especially smooth or overexposed ones, give detectors more to work with. Research detectors (SPA, RS analysis and CNN steganalysers) do better than these two.

## Tests

```powershell
.venv\Scripts\python -m unittest discover -s tests -v
```

The tests check round trips for both methods (including non-ASCII text), that no pixel changes by more than 1, that a wrong password doesn't reveal the message, capacity limits, extreme pixel values, that the chi-square test flags full replacement, the AUC calculation, and that the logistic regression separates simple data.
