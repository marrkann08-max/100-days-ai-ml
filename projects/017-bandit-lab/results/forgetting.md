# How fast should Thompson sampling forget?

Clicks lost after 5,000 visitors, average of 100 sites with 6 headlines.

| Discount per visitor | Memory (visitors) | Fixed rates | Drifting rates |
| ---: | ---: | ---: | ---: |
| 0.99 | ~100 | 189.7 | 415.2 |
| 0.995 | ~200 | 164.9 | 311.8 |
| 0.999 | ~1,000 | 100.1 | 175.7 |
| 0.9995 | ~2,000 | 79.1 | 189.7 |
| 0.9999 | ~10,000 | 58.8 | 270.4 |
| 1.0 | forever | 51.7 | 318.7 |
