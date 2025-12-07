from transformers import AutoModelForSequenceClassification, AutoTokenizer

_MODEL_NAME = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
_tokenizer = None
_model = None


def load_nli():
    global _tokenizer, _model
    if _tokenizer is None or _model is None:
        _tokenizer = AutoTokenizer.from_pretrained(_MODEL_NAME)
        _model = AutoModelForSequenceClassification.from_pretrained(_MODEL_NAME)
    return _tokenizer, _model


def get_nli_model_info():
    try:
        tok, mdl = load_nli()
        return {
            "ok": True,
            "name": _MODEL_NAME,
            "vocab_size": tok.vocab_size,
            "num_labels": mdl.num_labels,
        }
    except Exception as e:
        return {"ok": False, "error": str(e)}


def nli_relation(premise: str, hypothesis: str) -> str:
    tok, mdl = load_nli()
    inputs = tok(premise, hypothesis, return_tensors="pt", truncation=True)
    logits = mdl(**inputs).logits
    pred = int(logits.argmax(-1))
    return ["CONTRADICTION", "NEUTRAL", "ENTAILMENT"][pred]
