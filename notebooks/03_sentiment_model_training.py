# %% [markdown]
# # 03 - Sentiment Model Training (Module B1 + B2)
#
# Baseline: TF-IDF + Logistic Regression on `data/reviews.csv`.
# Stretch goal: fine-tuned DistilBERT via HuggingFace `transformers`.

# %%
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from scripts.train_all_models import train_sentiment_model  # noqa: E402

# %% [markdown]
# ## Baseline model (ships working out of the box)
# Swap `data/reviews.csv` for a real dataset (Kaggle "Women's E-Commerce
# Clothing Reviews" or an Amazon Reviews subset) with columns `review,sentiment`
# for a real capstone submission -- the training code doesn't need to change.

# %%
train_sentiment_model()

# %% [markdown]
# ## Stretch goal: DistilBERT fine-tuning
#
# ```python
# # pip install transformers datasets torch  (heavy deps, add only for this step)
# from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
# import pandas as pd
# from datasets import Dataset
#
# df = pd.read_csv("data/reviews.csv")
# label2id = {label: i for i, label in enumerate(sorted(df["sentiment"].unique()))}
# df["label"] = df["sentiment"].map(label2id)
#
# tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
# ds = Dataset.from_pandas(df[["review", "label"]])
# ds = ds.map(lambda x: tokenizer(x["review"], truncation=True, padding="max_length", max_length=128), batched=True)
# ds = ds.train_test_split(test_size=0.2, seed=42)
#
# model = AutoModelForSequenceClassification.from_pretrained(
#     "distilbert-base-uncased", num_labels=len(label2id)
# )
#
# args = TrainingArguments(
#     output_dir="models/distilbert_sentiment", num_train_epochs=3,
#     per_device_train_batch_size=16, evaluation_strategy="epoch", save_strategy="epoch",
# )
# trainer = Trainer(model=model, args=args, train_dataset=ds["train"], eval_dataset=ds["test"])
# trainer.train()
# model.save_pretrained("models/distilbert_sentiment")
# tokenizer.save_pretrained("models/distilbert_sentiment")
# ```
#
# Then update `app/services/nlp_service.py`'s `SentimentService` to load the
# saved HuggingFace model/tokenizer and run inference through it instead of
# the TF-IDF vectorizer + sklearn classifier.
