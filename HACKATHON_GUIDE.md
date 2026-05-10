# Hackathon 4 — Concept & Code Guide

A complete, viva-ready walkthrough of what this hackathon is doing, why each
piece exists, and the questions an evaluator usually asks.

---

## Table of Contents

1. [The big picture](#1-the-big-picture)
2. [Stage 1 — Siamese Network for Face Similarity](#2-stage-1--siamese-network-for-face-similarity)
3. [Stage 2 — Deploying on HuggingFace Spaces](#3-stage-2--deploying-on-huggingface-spaces)
4. [Stage 3 — Face Recognition (classifier on top of Siamese)](#4-stage-3--face-recognition-classifier-on-top-of-siamese)
5. [Stage 4 — Expression Recognition CNN](#5-stage-4--expression-recognition-cnn)
6. [Cross-cutting concepts](#6-cross-cutting-concepts-you-must-explain)
7. [Common viva questions and answers](#7-common-viva-questions-and-the-punch-line-answers)
8. [End-to-end mental model](#8-the-end-to-end-mental-model-in-one-paragraph)

---

## 1. The big picture

You're building **three** computer-vision capabilities and deploying them as one web app:

| Stage | Task | Model type | Output |
|---|---|---|---|
| 1 | Face similarity | Siamese CNN | A distance / similarity score |
| 3 | Face recognition (who is this?) | Siamese embedding + sklearn classifier | Person name |
| 4 | Expression recognition | Vanilla CNN classifier | One of 7 emotions |

All three are served behind a FastAPI app (`recognition_api/app/main.py`) running in a Docker container on a HuggingFace **Space**. Users upload a face image; the app returns the answer.

The orchestration trick worth remembering: **a Siamese network's inner CNN is just a feature extractor**. Once trained, you reuse it for both Stage 2 (similarity = compare two embeddings) and Stage 3 (recognition = classify the embedding).

---

## 2. Stage 1 — Siamese Network for Face Similarity

### 2.1 The problem with normal classification for faces

If you only have **5–10 photos per person**, training a normal classifier (1 person = 1 class) will overfit instantly. Worse, every time a new person joins your team, you'd have to retrain the whole net.

**Siamese networks fix this** by learning a *similarity function* instead of class labels:

> "Given two faces, return how similar they are."

Now adding a new person doesn't require retraining — you just store one of their embeddings.

### 2.2 What "Siamese" means

Two **identical** sub-networks (same architecture, same weights — that's why it's called Siamese, like twins) process two input images in parallel:

```
img1 ──► CNN(θ) ──► embedding e1 ─┐
                                  ├─► distance(e1, e2)
img2 ──► CNN(θ) ──► embedding e2 ─┘
```

The shared weights are the key — both branches see the world the same way, so two pictures of the same person should map to nearby points in embedding space, and pictures of different people to far-apart points.

### 2.3 The architecture in your notebook

```python
self.cnn1 = Sequential(
    ReflectionPad2d(1) → Conv2d(1,4,3) → ReLU → BatchNorm2d(4),
    ReflectionPad2d(1) → Conv2d(4,8,3) → ReLU → BatchNorm2d(8),
    ReflectionPad2d(1) → Conv2d(8,8,3) → ReLU → BatchNorm2d(8),
)
self.fc1 = Sequential(
    Linear(8*100*100, 500) → ReLU →
    Linear(500, 500)       → ReLU →
    Linear(500, 5)          # ← 5-D embedding
)
```

Things you need to be able to explain:

- **Why 1 input channel?** Faces are converted to grayscale (`.convert("L")`). Identity is mostly captured by texture/shape, not color, so going grayscale halves data and reduces overfitting.
- **Why ReflectionPad?** Plain zero-padding adds artificial dark borders the convolution will treat as edges. Reflection padding mirrors pixels at the boundary, so the conv sees realistic context at edges.
- **Why no MaxPool?** This is unusual. The network keeps the spatial dimension at 100×100 throughout the conv stack — that's why the FC input is `8*100*100 = 80,000` (huge). It works for tiny grayscale faces but is the main reason your model file is ~160 MB.
- **Why 5-D embedding?** Tiny output dimension forces the network to compress identity into a small vector — easier for downstream classifier, and Euclidean distance in 5-D is meaningful.
- **`forward_once` vs `forward`:** `forward_once` runs one image through the CNN; `forward` runs both and returns both embeddings. At inference you only need `forward_once` (to embed a single face).

### 2.4 The pair-mining dataset (`SiameseNetworkDataset`)

```python
should_get_same_class = random.randint(0, 1)
```

For each sample you randomly choose:

- 50% chance: pick a second image *of the same person* (genuine pair, label `0`)
- 50% chance: pick a second image *of a different person* (impostor pair, label `1`)

**Label convention is the opposite of what most people guess:** here `0 = similar`, `1 = dissimilar`. That's because the loss penalises *distance for genuine pairs* (label 0) and *closeness for impostor pairs* (label 1).

### 2.5 Contrastive loss

The training objective is:

```
L = (1 − y) · d² + y · max(0, m − d)²
```

where `d = ||e1 − e2||₂` (Euclidean distance) and `m` is a margin (here 2.0).

- **Genuine pair (y=0):** loss = `d²` → push embeddings together.
- **Impostor pair (y=1):** loss = `max(0, m − d)²` → push embeddings apart, but only until they're at least `m` apart. After that the loss is 0; you stop pulling them apart unnecessarily.

The margin is important because without it, the network could blow embeddings to infinity — a finite margin says "different is enough, beyond that don't bother."

### 2.6 Training

- **Optimizer:** Adam, lr=5e-4. Adam adapts per-parameter learning rates from gradient first/second moments — robust default for CV.
- **Batch size:** 64 pairs. Each forward pass evaluates 128 images.
- **Epochs:** 100. The dataset is small (400 images), so you can afford it.
- **No explicit val split:** Tests are on the held-out `testing/` folder visually only. Acceptable here because the goal is a *representation*, not a held-out classification metric.

### 2.7 Saving / loading

```python
state = {'net_dict': net.state_dict()}
torch.save(state, 'siamese_model.t7')
```

`state_dict()` is a dict mapping layer name → tensor. Saving the dict (not the whole model object) is the recommended PyTorch idiom because it's portable across code refactors.

---

## 3. Stage 2 — Deploying on HuggingFace Spaces

### 3.1 What a Space is

A HuggingFace Space is a container-as-a-service: you push a git repo, HF builds a Docker image and runs it. The flavor here is **Docker SDK** because the app uses FastAPI (not Gradio/Streamlit which Spaces also support natively).

### 3.2 The serving stack

```
Browser
  ↓ (multipart/form-data POST: image)
FastAPI route (main.py)
  ↓ (numpy array)
face_recognition.get_similarity(img1, img2)
  ↓
detected_face() → Haar cascade crops the face
  ↓
trnscm() → resize 100×100, to-tensor
  ↓
Siamese.forward_once() → 5-D embedding
  ↓
F.pairwise_distance() → scalar distance
  ↓ (rendered HTML)
Browser
```

### 3.3 `main.py` design choices to know

- `FastAPI` over Flask: async + auto OpenAPI docs.
- `app.mount("/static", ...)` serves uploaded images for re-display.
- Templates are Jinja2 HTML in `app/templates/`.
- CORS middleware so the embedded "Direct URL" iframe can talk to the API.
- Port **8001** must match `app_port: 8001` in your Space `README.md` and the `EXPOSE 8001` in the Dockerfile.

### 3.4 Dockerfile in plain English

1. Start from `python:3.11-bookworm`.
2. Install OS libs OpenCV and friends need (`libgl1-mesa-glx`, etc.).
3. `pip install -r requirements.txt`.
4. Create a non-root `myuser` (HF Spaces require non-root execution).
5. Copy the `app/` folder owned by that user.
6. Run `python app/main.py`.

### 3.5 Why `from .face_recognition_model import *`

The leading dot makes it a **relative import** (works when `app.Hackathon_setup` is a package, which it is in deployment). When running locally outside the package context, you'd remove the dot. The note in the file header is reminding you of this.

---

## 4. Stage 3 — Face Recognition (classifier on top of Siamese)

### 4.1 The pipeline

```
team image → CNN.forward_once → 5-D embedding → SVM → person ID
```

You **freeze** the Siamese (no more training) and **train only the classifier** on whatever team data you collected. With 1–5 images per teammate that's fine — SVMs are happy with small data.

### 4.2 Why SVM (RBF kernel)?

- Embeddings live in a 5-D space; SVMs handle low-dim, small-sample data well.
- RBF kernel handles non-linear class boundaries without needing a deep net.
- `probability=True` allows confidence scores if you want them.
- `joblib.dump` produces a tiny file (a few KB) that ships easily into your Space repo.

You also save a `DecisionTreeClassifier` as a fallback because the original notebook example downloaded `decision_tree_model.sav`. Either works.

### 4.3 `face_classes.json`

`ImageFolder` assigns class indices alphabetically. If your folders are `Person1, Person2, ...` the index→name mapping is preserved by saving:

```python
{v: k for k, v in finalClassifierDset.class_to_idx.items()}
```

The deployed `face_recognition_model.py` reads this file at import time so the deployed `classes` list stays in sync with whatever folder structure you trained on. Without it, the server falls back to the default `Person1..Person7` list, which **only works** if your folders happened to be named exactly that.

### 4.4 Inference (`get_face_class`) on the server

1. Detect face → crop largest face.
2. Resize 100×100 → tensor.
3. Run through Siamese `forward_once` → 5-D embedding (numpy).
4. `classifier.predict(embedding)` → integer index.
5. Look up `classes[idx]` → return string.

The model is cached (`_load_siamese`, `_load_face_classifier` use module-level globals) so the second request doesn't re-read disk.

---

## 5. Stage 4 — Expression Recognition CNN

### 5.1 Why this is an end-to-end classification problem

You have **~18,000 training images across 7 classes** — plenty of data per class. So a vanilla CNN with cross-entropy loss is the standard, sufficient choice. No Siamese needed.

### 5.2 Why 48×48 grayscale?

- It's the FER (Facial Expression Recognition) convention; the dataset is already at this resolution.
- Expressions are about *spatial structure* (mouth corner up = smile), not color → grayscale is fine.
- 48×48 keeps the model small and fast to train.

### 5.3 The architecture — and why each piece exists

```
Block 1: Conv(1→64) → BN → ReLU → Conv(64→64) → BN → ReLU → MaxPool(2)     # 48→24
Block 2: Conv(64→128) → BN → ReLU → Conv(128→128) → BN → ReLU → MaxPool(2) # 24→12
Block 3: Conv(128→256) → BN → ReLU → Conv(256→256) → BN → ReLU → MaxPool(2)# 12→6
Head:    Flatten → Dropout(0.5) → Linear(256·6·6 → 256) → ReLU → Dropout(0.5) → Linear(256 → 7)
```

- **Two convs before each pool (VGG-style):** deeper receptive field per pool stage without aggressive downsampling.
- **`padding=1` on 3×3 convs:** keeps spatial size the same so MaxPool is the *only* thing that shrinks the image — easy to reason about dimensions.
- **BatchNorm:** normalizes activations per channel within a batch. Speeds convergence, acts as a mild regularizer, allows higher LR.
- **MaxPool(2,2):** halves spatial dims, gives translation invariance, reduces compute.
- **Dropout 0.5 on the FC layers:** the FC layers have most of the parameters (`256*6*6*256 ≈ 2.4M`), so they overfit first. Dropout randomly zeros half of them at each training step.
- **No softmax in `forward`:** `nn.CrossEntropyLoss` expects raw logits and applies log-softmax internally. Adding softmax yourself would double-apply it.

### 5.4 Training loop choices

- **Optimizer:** Adam, lr=1e-3, weight_decay=1e-4 (tiny L2 regularization).
- **Scheduler:** `StepLR(step=8, gamma=0.5)` — every 8 epochs the LR halves. This lets early epochs explore broadly and late epochs fine-tune.
- **Loss:** `CrossEntropyLoss` — standard for multi-class classification.
- **Best-checkpoint saving:** every epoch we save **only if** test accuracy improved. Prevents you from accidentally keeping an overfit final-epoch model.

### 5.5 Augmentation

```python
transforms.RandomHorizontalFlip(p=0.5)
```

Mirroring a face still gives a valid emotion label, so flipping doubles your effective dataset cheaply. You **don't** flip vertically (upside-down faces aren't a real use case) or rotate aggressively (would distort expression cues).

The eval transform deliberately omits augmentation — at inference time you want deterministic behavior.

### 5.6 Evaluation metrics you should know

- **Accuracy:** simple, but can be misleading on imbalanced classes.
- **Confusion matrix:** rows = true class, cols = predicted class; diagonal = correct. Off-diagonals tell you what the model confuses (e.g., FEAR ↔ SURPRISE is a famous FER confusion).
- **Per-class precision/recall/F1** from `classification_report`: critical when classes are imbalanced (DISGUST is usually under-represented).

---

## 6. Cross-cutting concepts you must explain

### 6.1 Haar cascades (`detected_face`)

Classical pre-deep-learning face detector by Viola-Jones (2001). It looks for hand-crafted rectangular intensity patterns ("Haar features") that resemble face structure (dark eyes vs lighter cheeks). Properties:

- Fast, CPU-friendly.
- Works on grayscale.
- Brittle: fails on tilted faces, masks, dark lighting.
- Used here only as preprocessing; the deep model does the heavy lifting.

In code: `detectMultiScale(gray, 1.3, 5)` → scaleFactor 1.3 (image pyramid step), minNeighbors 5 (how many overlapping detections needed to accept).

### 6.2 OpenCV ↔ PIL conversion

OpenCV uses **BGR** by default; PIL/torchvision use **RGB**. The notebook code converts to grayscale before tensorizing, so the BGR-vs-RGB issue is sidestepped. But you'll hit it any time you mix the two libraries on color images.

### 6.3 `torchvision.transforms.Compose`

A pipeline of preprocessing steps applied lazily by the DataLoader:

- `Resize(...)`: spatial resize.
- `ToTensor()`: H×W×C uint8 [0,255] PIL → C×H×W float [0,1] tensor and channel-first ordering.
- Custom callables (like `rgb2gray`) work as long as they take and return a PIL Image (before `ToTensor`) or a Tensor (after).

The transform you train with **must** match the transform you infer with — that's why both notebook and `*_model.py` deployment files define the same `trnscm`.

### 6.4 `DataLoader` mechanics

- `batch_size`: examples per gradient step.
- `shuffle=True` for training (shuffle order each epoch), `False` for evaluation (deterministic).
- `num_workers`: subprocesses that pre-load batches in parallel.

### 6.5 `state_dict` vs full model save

`torch.save(model)` pickles the entire object — fragile across code changes. `torch.save(model.state_dict(), ...)` saves only weights — portable. To load you instantiate the class, then `load_state_dict()`. That's why the deployment file *re-defines* the model class — it needs a fresh instance to fill with weights.

### 6.6 `model.eval()` and `torch.no_grad()`

- `model.eval()`: switches BatchNorm and Dropout to inference mode. **Forgetting this is a top-3 deployment bug** — predictions become noisy because Dropout is still active and BN uses batch statistics instead of running averages.
- `torch.no_grad()`: disables autograd, saves memory, speeds inference 1.5–2×.

### 6.7 Why we cache the loaded models in module globals

Loading a 160-MB Siamese state_dict from disk on every request would add seconds to each call. Setting `_siamese_model = None` and lazily initializing it once amortizes that cost across the lifetime of the worker.

---

## 7. Common viva questions (and the punch-line answers)

| Q | A |
|---|---|
| Why a Siamese network and not a classifier for faces? | Few samples per identity, and want to support adding new identities without retraining. |
| What does the contrastive loss optimize? | Pulls genuine pairs together, pushes impostor pairs apart up to a margin. |
| What's the role of the margin? | Stops the loss from infinitely separating dissimilar pairs once they're "far enough." Without it the model is unstable. |
| Why label `0` for similar pairs? | Loss formula uses `(1−y)·d² + y·max(0,m−d)²`. y=0 keeps the distance term, which we want to *minimize* for similar pairs. |
| What does `forward_once` do? | Runs one image through the shared CNN to produce its embedding. |
| Why grayscale? | Identity/expression are largely color-invariant; halves channel count → less data → less overfitting. |
| Why ReflectionPad over zero-pad? | Avoids spurious dark borders at conv edges. |
| Why an SVM on Siamese embeddings instead of fine-tuning the CNN? | Few-shot per teammate; SVM handles small data; freezing the CNN keeps the deployed similarity model untouched. |
| Why save with `state_dict`? | Portable; doesn't pickle the class definition. |
| What does `BatchNorm2d(C)` actually do? | Normalizes each of the C channels using running statistics; learnable scale/shift per channel. |
| Why Dropout only in the FC head? | FC layers have most parameters (~2.4M of the CNN's params). Convs have weight-sharing already; Dropout there hurts more than it helps. |
| How does the server know the class names? | `face_classes.json` saved at training time is loaded by `face_recognition_model.py` at module import. |
| Why is `app_port: 8001` important? | HF Spaces routes traffic to whichever port the app declares; mismatched port = 502 errors. |
| What does `model.eval()` change? | Switches BN to running stats and disables Dropout. Required for deterministic inference. |
| Why `torch.no_grad()` at inference? | No gradients needed → less memory + faster forward pass. |
| What is `pairwise_distance` returning? | Euclidean distance per row in a batch (here, a 1-D tensor of length 1). |
| What's the shape of the FC input in Siamese? | `8 * 100 * 100 = 80,000` because there's no pooling — every spatial pixel survives. |
| What's the shape of the FC input in the expression CNN? | `256 * 6 * 6 = 9216` after three 2×2 max-pools. |
| Why best-checkpoint saving? | Final-epoch weights may be worse (overfit). You want the best epoch on validation. |
| Why is a confusion matrix more informative than accuracy on FER? | Class imbalance (DISGUST is rare) and natural confusions (FEAR↔SURPRISE) are invisible from a single accuracy number. |
| What happens if a face isn't detected? | `detected_face` returns 0; both deployment functions fall back to running the full image after grayscale conversion. |
| Why are the model files in Git LFS? | `.t7` files exceed GitHub's 100 MB limit; LFS streams large binaries instead of inlining them in the repo. |

---

## 8. The end-to-end mental model in one paragraph

> A Siamese CNN is trained on AT&T pair data with contrastive loss, learning to map any 100×100 grayscale face to a 5-D embedding where same-identity pairs are close and different-identity pairs are at least margin `m` apart. That same network is reused two ways at inference: (a) for **similarity**, by computing Euclidean distance between two embeddings; (b) for **recognition**, by passing the embedding to a small SVM trained on team faces. A separate, fully-supervised CNN is trained from scratch on FER data to map 48×48 grayscale faces to one of seven emotion classes. All three live behind a FastAPI service in a Docker container hosted on a HuggingFace Space, where each upload is first cropped via Haar-cascade face detection, transformed identically to training, and routed to the right model.

If you can give that paragraph back unprompted and answer ~80% of the table in section 7, you'll cruise through any review.
