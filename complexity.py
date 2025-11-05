import os
from typing import Dict, Tuple

import numpy as np
from PIL import Image
from skimage import img_as_ubyte
from skimage.color import rgb2gray
from skimage.feature import graycomatrix, graycoprops
from skimage.filters import sobel

try:
    import google.generativeai as genai  # type: ignore
    from dotenv import load_dotenv  # type: ignore
    _HAS_GEMINI = True
except Exception:
    _HAS_GEMINI = False


def _maybe_configure_gemini() -> None:
    global _HAS_GEMINI
    if not _HAS_GEMINI:
        return
    try:
        load_dotenv()
        api_key = os.getenv("GEMINI_API_KEY", "")
        if api_key:
            genai.configure(api_key=api_key)
        else:
            _HAS_GEMINI = False
    except Exception:
        _HAS_GEMINI = False


def compute_features(image_path: str) -> Dict[str, float]:
    """Compute multi-feature technical complexity metrics for a single image."""
    with Image.open(image_path) as im:
        im = im.convert("RGB")
        rgb = np.asarray(im)
        gray = rgb2gray(rgb)

    # Edge density via Sobel magnitude
    sob = np.abs(sobel(gray))
    threshold = np.percentile(sob, 75)
    edge_density = float((sob > threshold).mean())

    # Texture via GLCM (coarse quantization to 8-bit)
    gray_ubyte = img_as_ubyte(gray)
    distances = [1, 2, 4]
    angles = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
    glcm = graycomatrix(
        gray_ubyte, distances=distances, angles=angles, symmetric=True, normed=True
    )
    glcm_contrast = float(np.mean(graycoprops(glcm, "contrast")))

    # GLCM entropy
    p = glcm.astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        logp = np.log2(p, where=(p > 0))
        glcm_entropy = float(-np.sum(p * logp))

    # Frequency domain: high-frequency energy ratio
    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)
    magnitude = np.abs(fshift)
    h, w = magnitude.shape
    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    radius = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    cutoff = 0.25 * max(h, w)
    hf_mask = radius >= cutoff
    hf_energy = float((magnitude[hf_mask] ** 2).sum())
    total_energy = float((magnitude ** 2).sum()) + 1e-9
    hf_energy_ratio = hf_energy / total_energy

    # Color variance
    color_variance = float(np.var(rgb.astype(np.float32) / 255.0))

    return {
        "edge_density": edge_density,
        "glcm_contrast": glcm_contrast,
        "glcm_entropy": glcm_entropy,
        "hf_energy_ratio": hf_energy_ratio,
        "color_variance": color_variance,
    }


def compute_complexity_score(features: Dict[str, float]) -> float:
    """Combine normalized features into an overall complexity score [0, 1+]."""
    nd = lambda x, s: min(1.0, x / s)
    edge = nd(features["edge_density"], 0.25)
    contrast = nd(features["glcm_contrast"], 200.0)
    tentropy = nd(features["glcm_entropy"], 20.0)
    hf = nd(features["hf_energy_ratio"], 0.4)
    colvar = nd(features["color_variance"], 0.05)

    score = 0.25 * edge + 0.25 * hf + 0.20 * contrast + 0.20 * tentropy + 0.10 * colvar
    return float(score)


def recommend_model_by_features(
    image_path: str, threshold: float = 0.6
) -> Tuple[Dict[str, float], float, str, float]:
    feats = compute_features(image_path)
    score = compute_complexity_score(feats)
    model = "Teacher Model" if score >= threshold else "Student Model"
    return feats, score, model, threshold


def generate_explanation(
    features: Dict[str, float], score: float, model: str, threshold: float
) -> str:
    base_reason = (
        f"Composite score={score:.3f} (threshold {threshold}). Recommended: {model}. "
        f"Key signals — edges: {features['edge_density']:.3f}, texture contrast: {features['glcm_contrast']:.1f}, "
        f"GLCM entropy: {features['glcm_entropy']:.1f}, high‑freq ratio: {features['hf_energy_ratio']:.3f}, "
        f"color variance: {features['color_variance']:.4f}."
    )

    if not _HAS_GEMINI:
        return base_reason

    try:
        _maybe_configure_gemini()
        if not _HAS_GEMINI:
            return base_reason
        prompt = (
            "You are an expert ML assistant explaining a classification that chooses between two models: "
            "Teacher (quality-first) vs Student (efficiency-first). Use the following image features to justify the choice. "
            "Explain in 3-5 concise sentences, non-jargon and user-friendly, but technically grounded. "
            "Focus on how edges, texture (GLCM), high-frequency energy, and color variance relate to visual complexity. "
            "Avoid speculation beyond the features.\n\n"
            f"Features:\n"
            f"- Edge density: {features['edge_density']:.3f}\n"
            f"- GLCM contrast: {features['glcm_contrast']:.1f}\n"
            f"- GLCM entropy: {features['glcm_entropy']:.1f}\n"
            f"- High-frequency energy ratio: {features['hf_energy_ratio']:.3f}\n"
            f"- Color variance: {features['color_variance']:.4f}\n"
            f"Composite score: {score:.3f}\nThreshold: {threshold}\nSelected model: {model}"
        )
        model_client = genai.GenerativeModel("gemini-1.5-flash")
        response = model_client.generate_content(prompt)
        text = getattr(response, "text", "") or ""
        if text.strip():
            return text.strip()
    except Exception:
        pass
    return base_reason


def generate_short_summary(
    features: Dict[str, float], score: float, model: str, threshold: float
) -> str:
    """Return a concise 2–3 sentence summary tailored for end-users.

    Uses Gemini when available; otherwise falls back to a compact local message.
    """
    base = (
        f"Selected {model} based on composite complexity {score:.3f} (threshold {threshold}). "
        f"Signals: edges {features['edge_density']:.3f}, texture {features['glcm_contrast']:.1f}, "
        f"entropy {features['glcm_entropy']:.1f}, high‑freq {features['hf_energy_ratio']:.3f}."
    )
    if not _HAS_GEMINI:
        return base

    try:
        _maybe_configure_gemini()
        if not _HAS_GEMINI:
            return base
        prompt = (
            "Write a concise 2–3 sentence user-facing summary explaining why the system "
            "chose between Teacher (quality-first) and Student (efficiency-first) for an image. "
            "Use ONLY the provided metrics; avoid jargon. Keep it friendly and informative.\n\n"
            f"Metrics: edge_density={features['edge_density']:.3f}, glcm_contrast={features['glcm_contrast']:.1f}, "
            f"glcm_entropy={features['glcm_entropy']:.1f}, hf_energy_ratio={features['hf_energy_ratio']:.3f}, "
            f"color_variance={features['color_variance']:.4f}. Composite={score:.3f}. Threshold={threshold}. "
            f"Chosen={model}."
        )
        model_client = genai.GenerativeModel("gemini-1.5-flash")
        response = model_client.generate_content(prompt)
        text = getattr(response, "text", "") or ""
        return text.strip() or base
    except Exception:
        return base


