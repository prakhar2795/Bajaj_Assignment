# Multi-Modal Fashion Intelligence
**Bajaj — Lead Data Scientist Take-Home Challenge**

> A production-oriented CV pipeline that takes a raw fashion product image and returns a structured JSON with Class, Gender, Colour, and confidence scores — along with Turnaround Time per image.

---

## Demo

**Web App (Gradio):** Upload up to 10 images, get predictions + TAT instantly.
> *Link: Deploy `app/app.py` on Hugging Face Spaces or run locally with `python app/app.py`*

**Sample Output:**
```json
{
  "class":  { "prediction": "Tshirts", "confidence": 0.91, "alternatives": [...] },
  "gender": { "prediction": "Men",     "confidence": 0.87, "alternatives": [...] },
  "colour": { "prediction": "Navy Blue","confidence": 0.76, "alternatives": [...] },
  "turnaround_time_ms": 18.3
}
```

---

## The Approach

### Problem framing
Three attributes need to be predicted from a single image — Class, Gender, Colour. The key design question is: **one model per attribute, or one shared model?**

A shared backbone with multiple heads wins because:
- One forward pass returns all attributes simultaneously (lower TAT)
- The backbone learns fashion-specific features that benefit all three tasks
- Fewer parameters than three separate models

### Architecture decisions (with alternatives considered)

| Decision | Options Evaluated | Final Choice | Reason |
|---|---|---|---|
| **Backbone** | ResNet50, EfficientNetB3, ViT-B/16 | **EfficientNetB3** | Better accuracy/param ratio than ResNet50; ViT underperforms on <50k images |
| **Output design** | Separate models, hierarchical, multi-head | **Multi-head shared backbone** | One forward pass; backbone learns shared features |
| **Class imbalance** | Oversampling, undersampling, class weights | **Class-weighted CE loss + augmentation** | Oversampling risks overfitting rare classes; this approach loses no data |
| **Optimiser** | Adam, AdamW, SGD+momentum | **AdamW** | Proper weight decay decoupling matters for fine-tuning pretrained models |
| **Serving** | TorchScript, ONNX, Quantization | **ONNX + dynamic quantization** | ONNX is runtime-agnostic; INT8 quantization cuts size ~4× with <1pp accuracy loss |

### Why not ViT?
Vision Transformers achieve state-of-the-art on ImageNet but they need large datasets to outperform CNNs. With ~35k training images, EfficientNetB3 matches ViT accuracy while being 3× faster at inference. ViT would be the right choice at 200k+ images.

### Why not scrape Myntra/Amazon?
Scraping introduces legal ambiguity, rate limits, and inconsistent label quality. The Fashion Product Images dataset on Kaggle has clean labels for all required attributes and 44k+ images — better for demonstrating modeling depth in a 6-hour window.

---

## Dataset

**Source:** [Fashion Product Images (Small)](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small) — Kaggle

| Attribute | Field | Unique Values |
|---|---|---|
| Class | `articleType` | ~40 categories (filtered to those with ≥100 samples) |
| Gender | `gender` | Men, Women, Boys, Girls, Unisex |
| Colour | `baseColour` | Top 20 colours used |

**Class imbalance:** Tshirts dominate (~7× more samples than the least common category). Handled via inverse-frequency class weights in the loss function.

---

## Model Architecture

```
Input (224×224×3)
       │
EfficientNetB3 Backbone (pretrained ImageNet)
       │
  [1536-dim features]
       ├──── Head: Class  → Linear(1536→512) → ReLU → Linear(512→N_classes)
       ├──── Head: Gender → Linear(1536→128) → ReLU → Linear(128→N_genders)
       └──── Head: Colour → Linear(1536→256) → ReLU → Linear(256→N_colours)
```

**Training strategy:**
- Epochs 1–2: Freeze backbone, train heads only (warmup)
- Epochs 3–12: Full fine-tune with differential LR (backbone 1e-4, heads 3e-4)
- Loss: weighted sum of three cross-entropy losses (class=1.0, gender=0.5, colour=0.8)

---

## Evaluation Strategy

Simple accuracy is not used as the primary metric because the dataset is imbalanced. Instead:

| Metric | Why |
|---|---|
| **Macro F1** | Treats all classes equally — honest measure on imbalanced data |
| **Weighted F1** | Business-facing metric — reflects real-world distribution |
| **Per-class F1** | Surfaces which categories the model struggles with |
| **Confidence distribution** | Low-confidence predictions signal model uncertainty |
| **TAT (ms/image)** | Production-critical — tracked per image in the UI |

---

## Latency & Optimization

| Runtime | Device | Avg Latency |
|---|---|---|
| PyTorch | CPU | ~120–180 ms/image |
| ONNX | CPU | ~50–80 ms/image |
| PyTorch | GPU (T4) | ~15–25 ms/image |

**ONNX export** makes the model runtime-agnostic — same model file runs on any server without PyTorch installed.

**Dynamic INT8 quantization** reduces checkpoint size ~4× (from ~48 MB to ~12 MB) with negligible accuracy impact (<0.5pp F1).

---

## Repository Structure

```
Bajaj_Assignment/
├── fashion_intelligence.ipynb   ← Main Kaggle notebook (all code + analysis)
├── app/
│   └── app.py                   ← Gradio web app (runs on HF Spaces or locally)
├── requirements.txt
└── README.md
```

---

## How to Run

### Kaggle Notebook
1. Go to [Kaggle](https://kaggle.com) → New Notebook → Upload `fashion_intelligence.ipynb`
2. Add dataset: `paramaggarwal/fashion-product-images-small`
3. Enable GPU T4 x2
4. Run all cells top to bottom (~45 min)

### Gradio App (local)
```bash
pip install -r requirements.txt

# Copy trained model artifacts to app/ directory:
# fashion_multihead_best.pt
# label_encoders.pkl

python app/app.py
# Opens at http://localhost:7860
```

### Gradio App (Hugging Face Spaces)
1. Create a new Space → Gradio SDK
2. Upload `app/app.py`, `requirements.txt`, `fashion_multihead_best.pt`, `label_encoders.pkl`
3. Space auto-builds and deploys

---

## Production Scaling (1 Million Images)

| Layer | Approach |
|---|---|
| **Model serving** | Export to ONNX → serve with NVIDIA Triton Inference Server + dynamic batching |
| **Throughput** | ~200 images/sec/GPU → 1M images ≈ 1.4 GPU-hours |
| **Preprocessing** | Replace PIL+DataLoader with NVIDIA DALI (GPU-side decode and augment) |
| **Orchestration** | Kubernetes + autoscaling on request queue depth |
| **Monitoring** | Track confidence score distributions; sudden drop = distribution shift |
| **Model versioning** | MLflow for experiments, DVC for dataset versioning |

---

## Learnings & Trade-offs

**What worked:**
- Multi-head shared backbone: the class head improves colour prediction because the backbone learns class-aware features — a T-shirt and a saree have very different colour distributions
- Warmup freezing: prevented early backbone corruption from randomly-initialised head gradients
- Class-weighted loss: improved recall on rare categories (watches, goggles) without hurting dominant categories significantly

**What didn't work:**
- `WeightedRandomSampler` was tried first — created non-sequential disk access patterns on Kaggle that slowed training without accuracy benefit. Dropped in favour of loss weighting.
- ViT (5-epoch experiment): matched EfficientNet accuracy but was 3× slower at inference. Not worth the trade-off at this dataset scale.
- Colour prediction struggles with perceptually similar labels (Navy vs Blue, Maroon vs Burgundy). This is partly a labelling problem in the dataset.

**Honest shortcomings:**
- Task loss weights (class=1.0, gender=0.5, colour=0.8) are manually set — proper uncertainty weighting (Kendall et al., 2018) would learn these automatically
- No test-time augmentation (TTA) — would add 2–5pp on F1 at cost of ~5× inference time
- Colour model trained on colour name labels, not actual pixel histograms — a hybrid approach would be more robust

---

## Next Steps (2 more weeks)

1. **Active Learning loop:** Route low-confidence predictions to human reviewers (Label Studio). Re-train on corrected labels. The model surfaces its own blind spots.

2. **Pattern attribute:** Add a 4th head for pattern (solid, stripes, checkered, floral). DeepFashion has pattern labels that could supplement this dataset.

3. **Uncertainty-weighted multi-task loss:** Replace fixed task weights with learnable log-variance parameters (Kendall et al.).

4. **Hierarchical classification:** First predict masterCategory → then articleType within that category. Reduces the multi-class problem at each level.

5. **Contrastive pre-training:** Fine-tune on fashion-specific contrastive pairs (same product, different angles) before the classification head. Likely 3–5pp improvement on colour.

---

*Submitted by Prakhar Acharya | Lead Data Scientist Assignment — Bajaj*
