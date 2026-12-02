"""OpenRouter can report a canonical model ID without the free routing suffix."""
import io
import json
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from standalone.strong_baseline import decider


def score_model(model: str, cost: float = 0) -> dict:
    body = {
        "model": model,
        "provider": "Perplexity",
        "answers": {
            "relevance": {
                "type": "choice", "choice": "yes",
                "probabilities": {"yes": 0.75, "no": 0.25},
            },
        },
        "usage": {"cost": cost},
    }
    with patch.object(decider, "urlopen", return_value=io.BytesIO(json.dumps(body).encode())) as send:
        result = decider.request_score("Synthetic tool description", "fixture")
    assert json.loads(send.call_args.args[0].data)["model"] == decider.MODEL
    return result


canonical = "perplexity/pplx-decider-v1.3-20261112"
for model in (decider.MODEL, canonical + ":free", canonical, decider.MODEL.removesuffix(":free")):
    result = score_model(model)
    assert result["score"] == 0.75 and result["model"] == model

for model, cost, expected in (
    ("perplexity/pplx-decider-flash-v1.3:free", 0, "pplx-decider-flash-v1.3"),
    (canonical, 0.01, "nonzero cost"),
):
    try:
        score_model(model, cost)
    except decider.RunBlocked as exc:
        assert expected in str(exc)
    else:
        raise AssertionError(f"Incorrect model or pricing accepted: {model}")

print("OpenRouter Decisions model and billing guards passed")
