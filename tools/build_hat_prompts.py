"""Rebuild text vectors offline with the same CLIP model as hat_verifier."""
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hat_verifier import HatVerifier

LABELS = [
    "a construction worker's hard hat", "a rigid industrial safety helmet",
    "a baseball cap", "a knitted winter beanie", "a fabric bucket hat",
    "a soft peaked cap", "a wool ski mask or balaclava", "a wide brim sun hat",
    "a sweatshirt hood", "a straw hat", "a motorcycle helmet", "a bicycle helmet",
    "a bare human head with hair and no hat"
]


def build(hv):
    import torch
    from open_clip import tokenize
    templates = ["a photo of {}", "a close-up photo of {}", "a person wearing {}"]
    tokens = tokenize([t.format(c) for c in LABELS for t in templates]).to(hv.device)
    with torch.inference_mode():
        # CLIP uses the highest token id as its end token.
        out = hv._model.text_model(input_ids=tokens)
        states = out.last_hidden_state[torch.arange(len(tokens), device=tokens.device), tokens.argmax(1)]
        vectors = hv._model.text_projection(states)
        vectors = torch.nn.functional.normalize(vectors, dim=1).reshape(len(LABELS), -1, 512).mean(1)
        vectors = torch.nn.functional.normalize(vectors, dim=1).cpu().numpy()
    np.savez(ROOT / "models" / "hat_prompts.npz", vectors=vectors, labels=LABELS)
    return vectors


if __name__ == "__main__":
    build(HatVerifier())
