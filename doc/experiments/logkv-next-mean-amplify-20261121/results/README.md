# next Query / mean Key / amplification

Historical fixed-decay control; same initial weights, different implementation revisions.

| Task | Checkpoint | T | Exact / 256 | Control / 256 | Token accuracy | Control |
|---|---|---:|---:|---:|---:|---:|
| copying | best | 1 | 256 | 256 | 100.00% | 100.00% |
| copying | best | 16 | 256 | 256 | 100.00% | 100.00% |
| copying | best | 64 | 256 | 256 | 100.00% | 100.00% |
| copying | best | 256 | 256 | 256 | 100.00% | 100.00% |
| copying | best | 1024 | 256 | 256 | 100.00% | 100.00% |
| copying | best | 2048 | 256 | 256 | 100.00% | 100.00% |
| copying | best | 8192 | 0 | 256 | 66.80% | 100.00% |
| copying | best | 131072 | 0 | 256 | 56.91% | 100.00% |
| copying | final | 1 | 256 | 256 | 100.00% | 100.00% |
| copying | final | 16 | 256 | 256 | 100.00% | 100.00% |
| copying | final | 64 | 256 | 256 | 100.00% | 100.00% |
| copying | final | 256 | 256 | 256 | 100.00% | 100.00% |
| copying | final | 1024 | 256 | 256 | 100.00% | 100.00% |
| copying | final | 2048 | 255 | 256 | 99.96% | 100.00% |
| copying | final | 8192 | 7 | 256 | 76.41% | 100.00% |
| copying | final | 131072 | 0 | 256 | 52.70% | 100.00% |
| selective-copying | best | 1 | 256 | 256 | 100.00% | 100.00% |
| selective-copying | best | 16 | 256 | 235 | 100.00% | 99.06% |
| selective-copying | best | 64 | 256 | 94 | 100.00% | 90.39% |
| selective-copying | best | 256 | 249 | 29 | 99.69% | 81.25% |
| selective-copying | best | 1024 | 3 | 10 | 69.96% | 77.15% |
| selective-copying | best | 2048 | 0 | 14 | 60.00% | 77.50% |
| selective-copying | best | 8192 | 0 | 3 | 31.05% | 68.40% |
| selective-copying | best | 131072 | 0 | 0 | 12.70% | 41.05% |
| selective-copying | final | 1 | 256 | 256 | 100.00% | 100.00% |
| selective-copying | final | 16 | 256 | 239 | 100.00% | 99.30% |
| selective-copying | final | 64 | 256 | 112 | 100.00% | 90.82% |
| selective-copying | final | 256 | 255 | 35 | 99.96% | 82.62% |
| selective-copying | final | 1024 | 224 | 19 | 98.55% | 78.55% |
| selective-copying | final | 2048 | 59 | 30 | 86.60% | 80.55% |
| selective-copying | final | 8192 | 0 | 11 | 33.75% | 71.48% |
| selective-copying | final | 131072 | 0 | 0 | 12.85% | 48.24% |
