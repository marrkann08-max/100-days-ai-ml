Python standard library: trained on 9 of every 10 files, tested on the 10th (4,189,963 training characters, 20,000 test characters).

| Model | Bits per character |
| --- | --- |
| zlib (zip), test text alone | 2.19 |
| bz2, test text alone | 2.10 |
| lzma (xz), test text alone | 2.12 |
| 1-gram (sees 0 characters back) | 4.55 |
| 2-gram (sees 1 characters back) | 3.48 |
| 3-gram (sees 2 characters back) | 2.54 |
| 4-gram (sees 3 characters back) | 2.05 |
| 5-gram (sees 4 characters back) | 1.85 |
| 6-gram (sees 5 characters back) | 1.76 |
| 7-gram (sees 6 characters back) | 1.71 |
| 8-gram (sees 7 characters back) | 1.70 |

Effect of training size (7-gram):

| Training characters | Bits per character |
| --- | --- |
| 41,899 | 2.84 |
| 209,498 | 2.34 |
| 837,992 | 2.24 |
| 4,189,963 | 1.71 |
