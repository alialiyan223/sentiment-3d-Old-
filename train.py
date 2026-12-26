"""Fine-tune, upload and evaluate three 3-class models. Run: python train.py HF_USERNAME
pip install "transformers<5" datasets scikit-learn sentencepiece accelerate
Log in first; never write your token in this file."""
import sys, json, time, torch
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import (AutoTokenizer, AutoModelForSequenceClassification, Trainer,
                          TrainingArguments, DataCollatorWithPadding, set_seed)

user = sys.argv[1]
BASES = {"DistilBERT": "distilbert/distilbert-base-uncased",
         "ALBERT": "albert/albert-base-v2", "RoBERTa": "FacebookAI/roberta-base"}
NAMES = ["negative", "neutral", "positive"]
data = load_dataset("SetFit/sst5")  # labels 0-4
data = data.map(lambda r: {"labels": 0 if r["label"] < 2 else 1 if r["label"] == 2 else 2})

results = {}
for name, base in BASES.items():
    set_seed(42)
    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForSequenceClassification.from_pretrained(
        base, num_labels=3, id2label=dict(enumerate(NAMES)),
        label2id={n: i for i, n in enumerate(NAMES)})
    train = data["train"].map(lambda b: tok(b["text"], truncation=True, max_length=128),
                              batched=True, remove_columns=["text", "label", "label_text"])
    args = TrainingArguments(f"out-{name}", num_train_epochs=3, learning_rate=2e-5,
                             per_device_train_batch_size=32, weight_decay=0.01,
                             save_strategy="no", report_to="none", seed=42)
    Trainer(model=model, args=args, train_dataset=train,
            data_collator=DataCollatorWithPadding(tok)).train()
    repo = f"{user}/{name.lower()}-sst3"
    model.push_to_hub(repo); tok.push_to_hub(repo)

    model.cpu().eval()
    preds, times = [], []
    for text in data["test"]["text"]:
        x = tok(text, truncation=True, max_length=128, return_tensors="pt")
        t = time.perf_counter()
        with torch.no_grad():
            preds.append(model(**x).logits.argmax(-1).item())
        times.append((time.perf_counter() - t) * 1000)
    gold = data["test"]["labels"]
    results[name] = {"accuracy": accuracy_score(gold, preds),
                     "f1": f1_score(gold, preds, average="macro"),
                     "ms": sum(times) / len(times),
                     "size_mb": sum(p.numel() * p.element_size() for p in model.parameters()) / 1e6}
    print(name, results[name])
    json.dump(results, open("metrics.json", "w"), indent=2)
