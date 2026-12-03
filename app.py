"""Gradio inference app for Ball Python Morph Identifier.

Automatically loads either legacy v1/v2 torchvision checkpoints or v3+ timm
checkpoints via `src.model.load_model_from_checkpoint`, applying the exact
normalization, image size, crop mode, and EMA/live weights that match the
checkpoint's optimized thresholds.
"""
from __future__ import annotations

import json
import os

import gradio as gr
import torch
from huggingface_hub import hf_hub_download
from PIL import Image

from src.model import load_model_from_checkpoint
from src.transforms import get_eval_transform, predict_probs_tta

USE_OPTIMIZED_THRESHOLD = True
TTA_MODE = os.getenv("TTA_MODE", "hflip")  # "none", "hflip", or "hvflip"

REPO_ID = os.getenv("HF_REPO_ID", "samfhy/morphmarket_model")
MODEL_FILENAME = os.getenv("MODEL_FILENAME", "model_v2_epoch26.pt")
THRESHOLDS_FILENAME = os.getenv("THRESHOLDS_FILENAME", "optimal_thresholds_v2.json")
LOCAL_MODEL_PATH = os.getenv("LOCAL_MODEL_PATH")
LOCAL_THRESHOLDS_PATH = os.getenv("LOCAL_THRESHOLDS_PATH")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
hf_token = os.getenv("HF_TOKEN") or os.getenv("HF_token")

model_path = LOCAL_MODEL_PATH or hf_hub_download(
    repo_id=REPO_ID, filename=MODEL_FILENAME, token=hf_token
)
thresholds_path = LOCAL_THRESHOLDS_PATH or hf_hub_download(
    repo_id=REPO_ID, filename=THRESHOLDS_FILENAME, token=hf_token
)

# `weights="auto"` loads ema_state_dict on legacy v2 checkpoints (matching
# optimal_thresholds_v2.json) and model_state_dict on v3+ best.pt checkpoints.
model, meta = load_model_from_checkpoint(model_path, device=device, weights="auto")
labels: list[str] = meta["labels"]

with open(thresholds_path, "r", encoding="utf-8") as f:
    optimal_thresholds: dict[str, float] = json.load(f)

eval_transform = get_eval_transform(
    image_size=meta["image_size"],
    mean=meta["norm_mean"],
    std=meta["norm_std"],
    crop_mode=meta["crop_mode"],
)


def _predict_single(img: Image.Image) -> torch.Tensor:
    tensor = eval_transform(img.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        _, probs = predict_probs_tta(model, tensor, tta_mode=TTA_MODE)
    return probs.squeeze(0).cpu()


def predict(img: Image.Image | None, extra_files: list | None = None) -> dict[str, float]:
    images: list[Image.Image] = []
    if img is not None:
        images.append(img)
    if extra_files:
        for fobj in extra_files:
            path = fobj if isinstance(fobj, str) else getattr(fobj, "name", None)
            if path and os.path.exists(path):
                with Image.open(path) as im:
                    images.append(im.convert("RGB"))
    if not images:
        return {}

    # Average probabilities across all uploaded angles of the same snake
    probs_stack = torch.stack([_predict_single(im) for im in images], dim=0)
    predicted_probs = probs_stack.mean(dim=0).tolist()

    prediction_dict: dict[str, float] = {}
    for i, label in enumerate(labels):
        thresh = optimal_thresholds.get(label, 0.5) if USE_OPTIMIZED_THRESHOLD else 0.5
        if predicted_probs[i] >= thresh:
            prediction_dict[label] = float(predicted_probs[i])

    return prediction_dict


morph_list_md = ", ".join(sorted(labels))
example_rows = [
    ["enchi_albino_clown.png"],
    ["mojave_ghi.png"],
    ["hypo_banana_pastel_enchi.png"],
    ["yb_pastel_gravel.png"],
    ["ivory.png"],
]
existing_examples = [row for row in example_rows if os.path.exists(row[0])]

with gr.Blocks(title="Ball Python Morph Identifier") as demo:
    gr.Markdown("# Ball Python Morph Identifier")
    gr.Markdown("Upload or paste an image of your ball python to identify its morphs!")
    gr.Markdown(
        """
        If you're unfamiliar with snakes, ball pythons come in various patterns and colors,
        called *morphs*, which can be difficult to distinguish without expert knowledge.  
        This tool automatically identifies these unique variations, making identification accessible to everyone.  
        For subtle morphs (like Yellow Belly, Gravel, or Spotnose), uploading additional angles
        (belly/flank and headstamp) improves accuracy!
        """
    )

    with gr.Accordion(f"Click here to show all {len(labels)} identifiable morphs", open=False):
        gr.Markdown(morph_list_md)

    with gr.Row():
        with gr.Column(scale=1):
            img_input = gr.Image(type="pil", label="Upload/Paste Main Image")
            with gr.Accordion("Optional: add extra angles (head / belly)", open=False):
                extra_input = gr.File(
                    file_count="multiple",
                    file_types=["image"],
                    label="Additional photos of the same snake",
                )
            if existing_examples:
                gr.Examples(examples=existing_examples, inputs=[img_input])
            predict_btn = gr.Button("Identify Morphs", variant="primary")

        with gr.Column(scale=1):
            label_output = gr.Label(label="Predicted Morphs")

    predict_btn.click(fn=predict, inputs=[img_input, extra_input], outputs=label_output)

if __name__ == "__main__":
    demo.launch()
