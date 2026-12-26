import spaces  # must be imported before torch on ZeroGPU
import time, torch, gradio as gr
from transformers import AutoTokenizer, AutoModelForSequenceClassification

USER = "Alifd445"  # change this
MODELS = {n: f"{USER}/{n.lower()}-sst3" for n in ["DistilBERT", "ALBERT", "RoBERTa"]}
device = "cuda" if torch.cuda.is_available() else "cpu"
loaded = {n: (AutoTokenizer.from_pretrained(i),
              AutoModelForSequenceClassification.from_pretrained(i).to(device).eval())
          for n, i in MODELS.items()}

@spaces.GPU
def predict(text):
    text = (text or "").strip()
    if not text:
        raise gr.Error("Enter a sentence first.")
    out = {}
    for name, (tok, model) in loaded.items():
        x = tok(text, truncation=True, max_length=128, return_tensors="pt").to(device)
        start = time.perf_counter()
        with torch.no_grad():
            p = model(**x).logits.softmax(-1)[0].tolist()  # [negative, neutral, positive]
        i = max(range(3), key=p.__getitem__)
        out[name] = {"label": ["negative", "neutral", "positive"][i],
                     "confidence": p[i], "score": p[2] + 0.5 * p[1],
                     "ms": (time.perf_counter() - start) * 1000,
                     "params_m": sum(w.numel() for w in model.parameters()) / 1e6}
    return out

gr.Interface(predict, gr.Textbox(label="Sentence"), gr.JSON(label="Three models"),
             api_name="predict", title="Sentiment: three papers").launch()
