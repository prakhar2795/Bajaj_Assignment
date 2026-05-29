"""
Fashion Intelligence — Gradio Web App
Bajaj Lead Data Scientist Assignment

Hosted on Hugging Face Spaces.
Run locally: python app.py
"""

import time
import json
import pickle
import numpy as np
import gradio as gr
from PIL import Image
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
import timm

# ─── Model Definition (must match training) ──────────────────────────────────

class FashionMultiHead(nn.Module):
    def __init__(self, n_classes, n_genders, n_colours, dropout=0.3):
        super().__init__()
        self.backbone  = timm.create_model('efficientnet_b3', pretrained=False,
                                           num_classes=0, global_pool='avg')
        feat_dim       = self.backbone.num_features

        self.dropout   = nn.Dropout(dropout)
        self.head_class  = nn.Sequential(
            nn.Linear(feat_dim, 512), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(512, n_classes)
        )
        self.head_gender = nn.Sequential(
            nn.Linear(feat_dim, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, n_genders)
        )
        self.head_colour = nn.Sequential(
            nn.Linear(feat_dim, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, n_colours)
        )

    def forward(self, x):
        feat = self.dropout(self.backbone(x))
        return self.head_class(feat), self.head_gender(feat), self.head_colour(feat)


# ─── Load model & encoders ───────────────────────────────────────────────────

DEVICE  = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Paths — adjust if running locally vs HF Spaces
MODEL_PATH   = Path('fashion_multihead_best.pt')
ENCODER_PATH = Path('label_encoders.pkl')

with open(ENCODER_PATH, 'rb') as f:
    encoders = pickle.load(f)

le_class  = encoders['class']
le_gender = encoders['gender']
le_colour = encoders['colour']

model = FashionMultiHead(
    n_classes  = len(le_class.classes_),
    n_genders  = len(le_gender.classes_),
    n_colours  = len(le_colour.classes_),
)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.to(DEVICE)
model.eval()

# ─── Inference ───────────────────────────────────────────────────────────────

preprocess = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def predict_single(img: Image.Image) -> dict:
    t0     = time.perf_counter()
    tensor = preprocess(img.convert('RGB')).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        out_c, out_g, out_col = model(tensor)

    prob_c   = F.softmax(out_c,   dim=1).squeeze().cpu().numpy()
    prob_g   = F.softmax(out_g,   dim=1).squeeze().cpu().numpy()
    prob_col = F.softmax(out_col, dim=1).squeeze().cpu().numpy()

    tat_ms = (time.perf_counter() - t0) * 1000

    def top3(probs, encoder):
        top_idx = np.argsort(probs)[::-1][:3]
        return [{'label': encoder.classes_[i], 'confidence': round(float(probs[i]), 4)}
                for i in top_idx]

    return {
        'class':  {
            'prediction': le_class.classes_[prob_c.argmax()],
            'confidence': round(float(prob_c.max()), 4),
            'alternatives': top3(prob_c, le_class),
        },
        'gender': {
            'prediction': le_gender.classes_[prob_g.argmax()],
            'confidence': round(float(prob_g.max()), 4),
            'alternatives': top3(prob_g, le_gender),
        },
        'colour': {
            'prediction': le_colour.classes_[prob_col.argmax()],
            'confidence': round(float(prob_col.max()), 4),
            'alternatives': top3(prob_col, le_colour),
        },
        'turnaround_time_ms': round(tat_ms, 2),
    }


# ─── Gradio Interface ─────────────────────────────────────────────────────────

def process_images(images):
    """
    Accepts up to 10 images.
    Returns a JSON string and a formatted summary table.
    """
    if images is None:
        return '{}', 'No images uploaded.'

    if not isinstance(images, list):
        images = [images]

    images = images[:10]  # enforce max 10

    all_results = {}
    rows = []

    for i, img in enumerate(images, start=1):
        if isinstance(img, np.ndarray):
            img = Image.fromarray(img)

        result = predict_single(img)
        all_results[f'image_{i}'] = result

        rows.append(
            f"| {i} "
            f"| {result['class']['prediction']} ({result['class']['confidence']:.2f}) "
            f"| {result['gender']['prediction']} ({result['gender']['confidence']:.2f}) "
            f"| {result['colour']['prediction']} ({result['colour']['confidence']:.2f}) "
            f"| {result['turnaround_time_ms']:.1f} ms |"
        )

    header = (
        "| # | Class (conf) | Gender (conf) | Colour (conf) | TAT |\n"
        "|---|---|---|---|---|\n"
    )
    table = header + '\n'.join(rows)

    return json.dumps(all_results, indent=2), table


with gr.Blocks(title='Fashion Intelligence', theme=gr.themes.Soft()) as demo:

    gr.Markdown("""
    # 👕 Fashion Intelligence Pipeline
    **Multi-attribute fashion product classifier**

    Upload up to **10 product images**. The model returns:
    - 🏷️ **Class** — article type (T-shirt, Shirt, Jeans, etc.)
    - 👤 **Gender** — Men / Women / Unisex
    - 🎨 **Colour** — base colour prediction
    - ⏱️ **TAT** — turnaround time per image

    *Model: EfficientNetB3 multi-head, trained on 35k+ fashion product images.*
    """)

    with gr.Row():
        with gr.Column(scale=1):
            image_input = gr.Gallery(
                label='Upload Images (max 10)',
                columns=5,
                height=300,
                type='numpy',
            )
            run_btn = gr.Button('🔍 Analyse', variant='primary')

        with gr.Column(scale=1):
            summary_table = gr.Markdown(label='Results Summary')

    json_output = gr.JSON(label='Full JSON Output (per image)')

    gr.Markdown("""
    ---
    **Confidence scores** reflect model certainty (0–1). Values above 0.7 are generally reliable.

    **TAT** is measured from image preprocessing through to final prediction — reflects real inference cost.
    """)

    run_btn.click(
        fn=process_images,
        inputs=[image_input],
        outputs=[json_output, summary_table],
    )

    gr.Examples(
        examples=[],  # Add example image paths here if available locally
        inputs=image_input,
    )

if __name__ == '__main__':
    demo.launch(share=True)
