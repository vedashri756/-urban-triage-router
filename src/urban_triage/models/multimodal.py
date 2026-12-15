"""PyTorch Multimodal Fusion (CNN + TF-IDF Text + Context) with Grad-CAM saliency.

Compares Text-Only, Vision-Only (CNN), and Attention-Gated Multimodal Fusion
on cluster-grouped splits so duplicate reports never leak across train/test.
"""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, TensorDataset

from urban_triage.config import ARTIFACTS_DIR, HAZARD_CLASSES, IMAGE_SIZE, RANDOM_SEED


def pil_to_tensor_array(images: list[Image.Image], size: int = IMAGE_SIZE) -> np.ndarray:
    """Convert list of PIL Images to float32 NCHW numpy array normalized to [0, 1]."""
    arrs = []
    for img in images:
        resized = img.convert("RGB").resize((size, size))
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        arrs.append(np.transpose(arr, (2, 0, 1)))
    return np.stack(arrs, axis=0)


class VisionEncoder(nn.Module):
    """Compact 3-block CNN extracting spatial hazard features & Grad-CAM maps."""

    def __init__(self, out_dim: int = 64) -> None:
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d((2, 2))
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )

    def forward_with_fmap(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.conv1(x)
        h = self.conv2(h)
        fmap = self.conv3(h)
        emb = self.proj(self.pool(fmap))
        return emb, fmap

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb, _ = self.forward_with_fmap(x)
        return emb


class VisionOnlyNet(nn.Module):
    """Vision-only CNN predicting hazard class and severity."""

    def __init__(self, n_classes: int = 4) -> None:
        super().__init__()
        self.encoder = VisionEncoder(out_dim=64)
        self.hazard_head = nn.Linear(64, n_classes)
        self.sev_head = nn.Linear(64, 1)

    def forward(self, x_img: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        emb = self.encoder(x_img)
        return self.hazard_head(emb), self.sev_head(emb).squeeze(-1)


class MultimodalFusionNet(nn.Module):
    """Gated multimodal network fusing Vision CNN, TF-IDF text, and spatial/weather context."""

    def __init__(self, text_dim: int, context_dim: int = 3, n_classes: int = 4) -> None:
        super().__init__()
        self.vision_enc = VisionEncoder(out_dim=64)
        self.text_enc = nn.Sequential(
            nn.Linear(text_dim + context_dim, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(96, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )
        self.gate = nn.Sequential(
            nn.Linear(128, 64),
            nn.Sigmoid(),
        )
        self.fusion_mlp = nn.Sequential(
            nn.Linear(64 * 3, 96),
            nn.GELU(),
            nn.Dropout(0.15),
        )
        self.hazard_head = nn.Linear(96, n_classes)
        self.sev_head = nn.Linear(96, 1)

    def forward_with_fmap(
        self, x_img: torch.Tensor, x_txt_ctx: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h_vis, fmap = self.vision_enc.forward_with_fmap(x_img)
        h_txt = self.text_enc(x_txt_ctx)
        g = self.gate(torch.cat([h_vis, h_txt], dim=-1))
        h_gated = g * h_vis + (1.0 - g) * h_txt
        h = self.fusion_mlp(torch.cat([h_vis, h_txt, h_gated], dim=-1))
        return self.hazard_head(h), self.sev_head(h).squeeze(-1), fmap

    def forward(self, x_img: torch.Tensor, x_txt_ctx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits, sev, _ = self.forward_with_fmap(x_img, x_txt_ctx)
        return logits, sev


@dataclass
class MultimodalBundle:
    """Serializable multimodal triage bundle with baselines and ablation metrics."""

    vectorizer: TfidfVectorizer
    text_clf: LogisticRegression
    text_sev_reg: Ridge
    vision_state_dict: dict[str, Any]
    fusion_state_dict: dict[str, Any]
    text_dim: int
    ablation_metrics: list[dict[str, Any]]
    hazard_classes: list[str]


def _extract_context(df: pd.DataFrame) -> np.ndarray:
    return np.column_stack(
        [
            df["rain_index"].to_numpy(dtype=np.float32),
            df["hour_of_day"].to_numpy(dtype=np.float32) / 24.0,
            df["arterial_weight"].to_numpy(dtype=np.float32) / 2.0,
        ]
    ).astype(np.float32)


def _train_torch_model(
    model: nn.Module,
    loader: DataLoader,
    is_multimodal: bool,
    epochs: int = 16,
    lr: float = 2e-3,
) -> None:
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    ce_loss = nn.CrossEntropyLoss()
    huber_loss = nn.SmoothL1Loss()
    model.train()

    for _ in range(epochs):
        for batch in loader:
            optimizer.zero_grad()
            if is_multimodal:
                x_img, x_tc, y_cls, y_sev = batch
                logits, sev_pred = model(x_img, x_tc)
            else:
                x_img, y_cls, y_sev = batch
                logits, sev_pred = model(x_img)
            loss = ce_loss(logits, y_cls) + 0.65 * huber_loss(sev_pred, y_sev)
            loss.backward()
            optimizer.step()


def train_multimodal_models(
    reports_df: pd.DataFrame,
    images: list[Image.Image],
    artifacts_dir: Path = ARTIFACTS_DIR,
    seed: int = RANDOM_SEED,
) -> MultimodalBundle:
    """Train Text-Only, Vision-Only CNN, and Multimodal Fusion on cluster-grouped split."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    label_to_idx = {c: i for i, c in enumerate(HAZARD_CLASSES)}
    y_cls_all = reports_df["true_hazard"].map(label_to_idx).to_numpy(dtype=np.int64)
    y_sev_all = reports_df["true_severity"].to_numpy(dtype=np.float32)

    gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
    tr_idx, te_idx = next(gss.split(reports_df, y_cls_all, groups=reports_df["true_cluster_id"]))

    # 1. Text-Only Baseline (TF-IDF + LogisticRegression / Ridge)
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=320, min_df=2)
    X_txt_tr = vectorizer.fit_transform(reports_df.iloc[tr_idx]["description"]).toarray().astype(np.float32)
    X_txt_te = vectorizer.transform(reports_df.iloc[te_idx]["description"]).toarray().astype(np.float32)

    text_clf = LogisticRegression(max_iter=1000, C=2.0, random_state=seed)
    text_clf.fit(X_txt_tr, y_cls_all[tr_idx])
    text_sev_reg = Ridge(alpha=1.0)
    text_sev_reg.fit(X_txt_tr, y_sev_all[tr_idx])

    p_txt_te = text_clf.predict(X_txt_te)
    sev_txt_te = np.clip(text_sev_reg.predict(X_txt_te), 1.0, 3.0)

    # 2. Vision-Only CNN
    X_img_all = pil_to_tensor_array(images)
    X_img_tr = torch.from_numpy(X_img_all[tr_idx])
    X_img_te = torch.from_numpy(X_img_all[te_idx])
    y_cls_tr_t = torch.from_numpy(y_cls_all[tr_idx])
    y_sev_tr_t = torch.from_numpy(y_sev_all[tr_idx])

    vis_loader = DataLoader(
        TensorDataset(X_img_tr, y_cls_tr_t, y_sev_tr_t), batch_size=48, shuffle=True
    )
    vision_net = VisionOnlyNet(n_classes=len(HAZARD_CLASSES))
    _train_torch_model(vision_net, vis_loader, is_multimodal=False, epochs=16, lr=2e-3)

    vision_net.eval()
    with torch.no_grad():
        v_logits, v_sev = vision_net(X_img_te)
        p_vis_te = v_logits.argmax(dim=-1).numpy()
        sev_vis_te = np.clip(v_sev.numpy(), 1.0, 3.0)

    # 3. Multimodal Gated Fusion (CNN + TF-IDF + Context)
    X_ctx_all = _extract_context(reports_df)
    X_tc_tr = torch.from_numpy(np.hstack([X_txt_tr, X_ctx_all[tr_idx]]))
    X_tc_te = torch.from_numpy(np.hstack([X_txt_te, X_ctx_all[te_idx]]))

    fus_loader = DataLoader(
        TensorDataset(X_img_tr, X_tc_tr, y_cls_tr_t, y_sev_tr_t), batch_size=48, shuffle=True
    )
    fusion_net = MultimodalFusionNet(text_dim=X_txt_tr.shape[1], context_dim=3, n_classes=len(HAZARD_CLASSES))
    _train_torch_model(fusion_net, fus_loader, is_multimodal=True, epochs=18, lr=2e-3)

    fusion_net.eval()
    with torch.no_grad():
        f_logits, f_sev = fusion_net(X_img_te, X_tc_te)
        p_fus_te = f_logits.argmax(dim=-1).numpy()
        sev_fus_te = np.clip(f_sev.numpy(), 1.0, 3.0)

    y_cls_te = y_cls_all[te_idx]
    y_sev_te = y_sev_all[te_idx]

    ablation_metrics = [
        {
            "modality": "Text-Only (TF-IDF + Linear)",
            "hazard_accuracy": round(float(accuracy_score(y_cls_te, p_txt_te)), 4),
            "hazard_macro_f1": round(float(f1_score(y_cls_te, p_txt_te, average="macro")), 4),
            "severity_mae": round(float(mean_absolute_error(y_sev_te, sev_txt_te)), 4),
            "severity_exact_acc": round(float(accuracy_score(y_sev_te, np.rint(sev_txt_te))), 4),
        },
        {
            "modality": "Vision-Only (PyTorch CNN)",
            "hazard_accuracy": round(float(accuracy_score(y_cls_te, p_vis_te)), 4),
            "hazard_macro_f1": round(float(f1_score(y_cls_te, p_vis_te, average="macro")), 4),
            "severity_mae": round(float(mean_absolute_error(y_sev_te, sev_vis_te)), 4),
            "severity_exact_acc": round(float(accuracy_score(y_sev_te, np.rint(sev_vis_te))), 4),
        },
        {
            "modality": "Multimodal Gated Fusion (CNN + NLP + Context)",
            "hazard_accuracy": round(float(accuracy_score(y_cls_te, p_fus_te)), 4),
            "hazard_macro_f1": round(float(f1_score(y_cls_te, p_fus_te, average="macro")), 4),
            "severity_mae": round(float(mean_absolute_error(y_sev_te, sev_fus_te)), 4),
            "severity_exact_acc": round(float(accuracy_score(y_sev_te, np.rint(sev_fus_te))), 4),
        },
    ]

    bundle = MultimodalBundle(
        vectorizer=vectorizer,
        text_clf=text_clf,
        text_sev_reg=text_sev_reg,
        vision_state_dict=vision_net.state_dict(),
        fusion_state_dict=fusion_net.state_dict(),
        text_dim=int(X_txt_tr.shape[1]),
        ablation_metrics=ablation_metrics,
        hazard_classes=list(HAZARD_CLASSES),
    )
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, artifacts_dir / "multimodal_bundle.joblib")
    return bundle


def load_multimodal_bundle(artifacts_dir: Path = ARTIFACTS_DIR) -> MultimodalBundle:
    path = artifacts_dir / "multimodal_bundle.joblib"
    if not path.exists():
        raise FileNotFoundError(f"Multimodal bundle not found at {path}. Run scripts/run_benchmark.py first.")
    return joblib.load(path)


class MultimodalPredictor:
    """Inference wrapper producing Text, Vision, Fused predictions, and Grad-CAM heatmaps."""

    def __init__(self, bundle: MultimodalBundle) -> None:
        self.bundle = bundle
        self.vision_net = VisionOnlyNet(n_classes=len(bundle.hazard_classes))
        self.vision_net.load_state_dict(bundle.vision_state_dict)
        self.vision_net.eval()

        self.fusion_net = MultimodalFusionNet(
            text_dim=bundle.text_dim, context_dim=3, n_classes=len(bundle.hazard_classes)
        )
        self.fusion_net.load_state_dict(bundle.fusion_state_dict)
        self.fusion_net.eval()

    def predict_batch(self, df: pd.DataFrame, images: list[Image.Image]) -> pd.DataFrame:
        """Annotate a DataFrame of 311 reports with predicted hazard, severity, and entropy."""
        X_txt = self.bundle.vectorizer.transform(df["description"]).toarray().astype(np.float32)
        X_ctx = _extract_context(df)
        X_tc = torch.from_numpy(np.hstack([X_txt, X_ctx]))
        X_img = torch.from_numpy(pil_to_tensor_array(images))

        txt_preds = self.bundle.text_clf.predict(X_txt)
        with torch.no_grad():
            vis_logits, _ = self.vision_net(X_img)
            vis_preds = vis_logits.argmax(dim=-1).numpy()

            fus_logits, fus_sev = self.fusion_net(X_img, X_tc)
            probs = torch.softmax(fus_logits, dim=-1).numpy()
            fus_preds = probs.argmax(axis=-1)
            sev_scores = np.clip(fus_sev.numpy(), 1.0, 3.0)

        entropy = -np.sum(probs * np.log(np.clip(probs, 1e-8, 1.0)), axis=-1)
        out = df.copy()
        out["text_only_hazard"] = [self.bundle.hazard_classes[i] for i in txt_preds]
        out["vision_only_hazard"] = [self.bundle.hazard_classes[i] for i in vis_preds]
        out["predicted_hazard"] = [self.bundle.hazard_classes[i] for i in fus_preds]
        out["severity_score"] = np.round(sev_scores, 3)
        out["severity_level"] = np.clip(np.rint(sev_scores), 1, 3).astype(int)
        out["uncertainty_entropy"] = np.round(entropy, 4)
        for c_i, c_name in enumerate(self.bundle.hazard_classes):
            out[f"prob_{c_name}"] = np.round(probs[:, c_i], 4)
        return out

    def compute_gradcam_overlay_b64(
        self,
        img: Image.Image,
        description: str,
        rain_index: float,
        hour_of_day: int,
        arterial_weight: float,
    ) -> tuple[dict[str, Any], str]:
        """Run single-report prediction with Grad-CAM visual saliency heatmap overlay."""
        X_txt = self.bundle.vectorizer.transform([description]).toarray().astype(np.float32)
        X_ctx = np.array([[rain_index, hour_of_day / 24.0, arterial_weight / 2.0]], dtype=np.float32)
        X_tc = torch.from_numpy(np.hstack([X_txt, X_ctx]))
        X_img = torch.from_numpy(pil_to_tensor_array([img]))

        self.fusion_net.zero_grad()
        logits, sev, fmap = self.fusion_net.forward_with_fmap(X_img, X_tc)
        fmap.retain_grad()
        probs = torch.softmax(logits, dim=-1)[0]
        pred_idx = int(probs.argmax().item())

        score = logits[0, pred_idx]
        score.backward()

        grads = fmap.grad[0]  # (C, H, W)
        weights = grads.mean(dim=(1, 2))  # (C,)
        cam = torch.relu((weights[:, None, None] * fmap[0]).sum(dim=0)).detach().numpy()
        if cam.max() > 1e-6:
            cam = cam / cam.max()

        # Upsample heatmap and blend onto original RGB image
        cam_img = Image.fromarray((cam * 255).astype(np.uint8)).resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
        cam_arr = np.asarray(cam_img, dtype=np.float32) / 255.0
        orig_arr = np.asarray(img.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE)), dtype=np.float32)

        # Red-Amber thermal overlay
        heat_rgb = np.zeros_like(orig_arr)
        heat_rgb[..., 0] = 255.0 * cam_arr
        heat_rgb[..., 1] = 140.0 * (cam_arr ** 1.5)
        blended = np.clip(0.55 * orig_arr + 0.45 * heat_rgb, 0, 255).astype(np.uint8)
        overlay = Image.fromarray(blended, mode="RGB").resize((192, 192), Image.NEAREST)

        buf = io.BytesIO()
        overlay.save(buf, format="PNG")
        heatmap_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        probs_np = probs.detach().numpy()
        entropy = float(-np.sum(probs_np * np.log(np.clip(probs_np, 1e-8, 1.0))))
        txt_pred = self.bundle.hazard_classes[int(self.bundle.text_clf.predict(X_txt)[0])]
        with torch.no_grad():
            vis_pred = self.bundle.hazard_classes[int(self.vision_net(X_img)[0].argmax().item())]

        sev_score = float(np.clip(sev.item(), 1.0, 3.0))
        info = {
            "predicted_hazard": self.bundle.hazard_classes[pred_idx],
            "hazard_probabilities": {
                c: round(float(probs_np[i]), 4) for i, c in enumerate(self.bundle.hazard_classes)
            },
            "text_only_hazard": txt_pred,
            "vision_only_hazard": vis_pred,
            "severity_score": round(sev_score, 3),
            "severity_level": int(np.clip(round(sev_score), 1, 3)),
            "uncertainty_entropy": round(entropy, 4),
        }
        return info, heatmap_b64
