# Gadget Review Intelligence (NLP)

**A sentiment classifier and complaint-driver analysis on 21,704 electronics and gadget product reviews. It tells a retailer like [GadgetHub](https://github.com/ibuild-ai/gadgethub-powerbi) what actually turns a customer into a one-star review.**

![What drives bad gadget reviews](images/complaint-drivers.png)

## Key findings

- **After-sales service is the biggest driver of bad reviews.** Mentions of the seller, returns, warranty or customer service are **3.1× more common in 1–2 star reviews** than in 4–5 star ones, and 41% of those reviews are one-star. Product faults are forgiven more readily than poor support.
- **Durability comes next (1.4×).** "Broke", "stopped working" and "cheaply made" signal products to drop or stop discounting.
- **Battery, charging and connectivity are mentioned often but split evenly** (about 1.1×). Customers discuss them in good and bad reviews alike, so they reflect expectations rather than failures.
- **Sound quality and fit show up in happy reviews** (0.6–0.8×), so they are the features worth leading with in marketing.

## Model

| Model | Accuracy | Macro F1 |
|---|---|---|
| Majority-class baseline | 47.6% | 0.21 |
| **TF-IDF (1–2 grams) + logistic regression** | **73.2%** | **0.68** |

- Evaluated on the dataset's held-out test split (519 gadget reviews), not used in training.
- F1 by class: negative 0.81, positive 0.80, neutral 0.42. Three-star reviews are mixed by nature ("good, **but**…"), and the model's top neutral terms are *but*, *however* and *except*.
- A 5-class star model predicts ratings with a mean error of **0.65 stars**, against 1.25 for always predicting the average, and lands within one star **92%** of the time.

Full numbers are in [`results/metrics.json`](results/metrics.json), [`results/aspects.csv`](results/aspects.csv) and [`results/top_terms.csv`](results/top_terms.csv).

## Method

1. **Data:** the English subset of the Multilingual Amazon Reviews Corpus ([`SetFit/amazon_reviews_multi_en`](https://huggingface.co/datasets/SetFit/amazon_reviews_multi_en)), filtered to electronics and gadgets with a keyword rule (phones, chargers, earbuds, laptops, speakers and so on).
2. **Sentiment:** 1–2 stars = negative, 3 = neutral, 4–5 = positive. TF-IDF features with a class-balanced logistic regression, chosen because it is fast, transparent and its weights can be read directly.
3. **Complaint drivers:** a rule-based aspect lexicon (10 topics). For each topic: how often it appears, the average rating when mentioned, and the *negativity lift*, meaning how much more often it appears in negative reviews than positive ones.

## Run it

```bash
# download the data (about 26 MB)
curl -L -o data/train.parquet https://huggingface.co/api/datasets/SetFit/amazon_reviews_multi_en/parquet/default/train/0.parquet
curl -L -o data/test.parquet  https://huggingface.co/api/datasets/SetFit/amazon_reviews_multi_en/parquet/default/test/0.parquet
pip install pandas pyarrow scikit-learn pillow
python scripts/analyze.py
```

## Next steps

- Replace the keyword lexicon with zero-shot or LLM-based aspect tagging, validated on a hand-labelled sample
- Fine-tune a small transformer (DistilBERT) and compare it with the TF-IDF baseline
- Apply the pipeline to Nigerian e-commerce reviews (Jumia, Konga) for GadgetHub's own product range

---
Abduljaleel AbdulSamad · [Portfolio](https://ibuild-ai.github.io/data-portfolio/) · [LinkedIn](https://www.linkedin.com/in/ibuild-ai)
