# Recall@10 at equal index size

Means over seeds 0–2; TieredQ is interpolated between measured budgets.

| Dataset | Size (b/dim) | Reference | Reference recall | TieredQ | Δ points | TieredQ, November |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| SIFT 1M · 128d | 1.75 | RaBitQ | 0.2495 | 0.7227 | +47.32 | 0.6314 |
| SIFT 1M · 128d | 3.25 | RaBitQ | 0.5484 | 0.8919 | +34.35 | 0.8648 |
| SIFT 1M · 128d | 5.25 | RaBitQ | 0.8450 | 0.9676 | +12.26 | – |
| SIFT 1M · 128d | 1.75 | Qdrant TQ+ | 0.2685 | 0.7227 | +45.42 | 0.6315 |
| SIFT 1M · 128d | 2.75 | Qdrant TQ+ | 0.5606 | 0.8546 | +29.40 | 0.8132 |
| SIFT 1M · 128d | 4.75 | Qdrant TQ+ | 0.8525 | 0.9572 | +10.47 | 0.9487 |
| GloVe 1M · 200d | 1.76 | RaBitQ | 0.4057 | 0.5667 | +16.11 | 0.5487 |
| GloVe 1M · 200d | 3.36 | RaBitQ | 0.6526 | 0.8239 | +17.12 | 0.8286 |
| GloVe 1M · 200d | 5.92 | RaBitQ | 0.8806 | – | – | – |
| GloVe 1M · 200d | 1.32 | Qdrant TQ+ | 0.3556 | 0.4550 | +9.94 | 0.4301 |
| GloVe 1M · 200d | 2.32 | Qdrant TQ+ | 0.6228 | 0.6838 | +6.10 | 0.6793 |
| GloVe 1M · 200d | 4.32 | Qdrant TQ+ | 0.8818 | 0.9070 | +2.52 | 0.9050 |
| Landmark-Nomic 760K · 768d | 1.13 | RaBitQ | 0.7462 | 0.8855 | +13.93 | – |
| Landmark-Nomic 760K · 768d | 2.21 | RaBitQ | 0.8592 | 0.9531 | +9.39 | – |
| Landmark-Nomic 760K · 768d | 4.21 | RaBitQ | 0.9524 | – | – | – |
| Landmark-Nomic 760K · 768d | 1.08 | Qdrant TQ+ | 0.6959 | 0.8800 | +18.41 | – |
| Landmark-Nomic 760K · 768d | 2.08 | Qdrant TQ+ | 0.8414 | 0.9486 | +10.72 | – |
| Landmark-Nomic 760K · 768d | 4.08 | Qdrant TQ+ | 0.9523 | 0.9873 | +3.50 | – |
| DBpedia-Gemini 99K · 768d | 1.13 | RaBitQ | 0.7216 | 0.8264 | +10.48 | 0.8254 |
| DBpedia-Gemini 99K · 768d | 2.21 | RaBitQ | 0.8549 | 0.9347 | +7.97 | 0.9277 |
| DBpedia-Gemini 99K · 768d | 4.21 | RaBitQ | 0.9516 | 0.9825 | +3.10 | – |
| DBpedia-Gemini 99K · 768d | 1.09 | Qdrant TQ+ | 0.6980 | 0.8185 | +12.05 | 0.8173 |
| DBpedia-Gemini 99K · 768d | 2.09 | Qdrant TQ+ | 0.8398 | 0.9263 | +8.65 | 0.9256 |
| DBpedia-Gemini 99K · 768d | 4.09 | Qdrant TQ+ | 0.9521 | 0.9810 | +2.89 | 0.9827 |
| DBpedia-OpenAI 1M · 1536d | 1.06 | RaBitQ | 0.8296 | 0.8962 | +6.67 | 0.8976 |
| DBpedia-OpenAI 1M · 1536d | 2.10 | RaBitQ | 0.9101 | 0.9546 | +4.45 | 0.9551 |
| DBpedia-OpenAI 1M · 1536d | 4.10 | RaBitQ | 0.9701 | – | – | 0.9892 |
| DBpedia-OpenAI 1M · 1536d | 1.04 | Qdrant TQ+ | 0.8270 | 0.8944 | +6.74 | 0.8949 |
| DBpedia-OpenAI 1M · 1536d | 2.04 | Qdrant TQ+ | 0.9104 | 0.9527 | +4.23 | 0.9538 |
| DBpedia-OpenAI 1M · 1536d | 4.04 | Qdrant TQ+ | 0.9723 | 0.9875 | +1.52 | 0.9882 |
| MS MARCO-Cohere 1M · 1024d | 1.09 | RaBitQ | 0.7619 | 0.8605 | +9.86 | 0.8636 |
| MS MARCO-Cohere 1M · 1024d | 2.16 | RaBitQ | 0.8727 | 0.9478 | +7.51 | 0.9498 |
| MS MARCO-Cohere 1M · 1024d | 4.16 | RaBitQ | 0.9571 | – | – | 0.9883 |
| MS MARCO-Cohere 1M · 1024d | 1.06 | Qdrant TQ+ | 0.7554 | 0.8560 | +10.06 | 0.8565 |
| MS MARCO-Cohere 1M · 1024d | 2.06 | Qdrant TQ+ | 0.8721 | 0.9444 | +7.23 | 0.9445 |
| MS MARCO-Cohere 1M · 1024d | 4.06 | Qdrant TQ+ | 0.9615 | 0.9866 | +2.51 | 0.9870 |
