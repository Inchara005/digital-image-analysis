from __future__ import annotations

import io
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from skimage.feature import graycomatrix, graycoprops

st.set_page_config(page_title="PixelLab | Image Analysis", page_icon="🔬", layout="wide")

st.markdown("""
<style>
:root { --ink:#172b4d; --blue:#2855a6; --pale:#f3f6fc; }
.block-container { padding-top: 1.6rem; max-width: 1400px; }
[data-testid="stSidebar"] { background: #f3f6fc; }
.hero { background: linear-gradient(120deg,#172b4d,#2855a6); padding: 1.5rem 1.8rem; border-radius: 16px; color:white; margin-bottom:1rem; }
.hero h1 { color:white; margin:0; font-size:2.1rem; }
.hero p { color:#dce7ff; margin:.35rem 0 0; }
[data-testid="stMetric"] { background:#f3f6fc; border:1px solid #e3eaf5; padding:14px 16px; border-radius:14px; }
.stButton > button, .stDownloadButton > button { border-radius:10px; font-weight:650; }
[data-testid="stFileUploader"] { background:#f6f8fc; border:1px dashed #91a9d1; padding:12px; border-radius:14px; }
[data-testid="stTabs"] button { font-weight:650; }
.dataset-card { background:linear-gradient(120deg,#f3f7ff,#edf4ff); border:1px solid #dce7fb; border-radius:16px; padding:18px 22px; margin:12px 0 18px; }
.dataset-kicker { color:#5472a5; font-size:.78rem; font-weight:700; text-transform:uppercase; letter-spacing:.09em; }
.dataset-title { color:#172b4d; font-size:1.25rem; font-weight:750; margin-top:4px; }
.dataset-sub { color:#536784; margin-top:5px; }
</style>
<div class="hero"><h1>Intelligent Image Processing and Analysis System</h1><p>Inchara · MTech Data Science</p></div>
""", unsafe_allow_html=True)


def pil_to_bgr(image: Image.Image) -> np.ndarray:
    rgb = np.asarray(image.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def get_image_bytes(img: np.ndarray) -> bytes:
    ok, data = cv2.imencode(".png", img)
    return data.tobytes() if ok else b""


def process_image(img: np.ndarray, operation: str, strength: int) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if operation == "Original":
        return img
    if operation == "Grayscale":
        return gray
    if operation == "Histogram equalization":
        return cv2.equalizeHist(gray)
    if operation == "CLAHE contrast":
        return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    if operation == "Gaussian smoothing":
        return cv2.GaussianBlur(img, (strength * 2 + 1, strength * 2 + 1), 0)
    if operation == "Median denoising":
        return cv2.medianBlur(img, strength * 2 + 1)
    if operation == "Sharpening":
        blur = cv2.GaussianBlur(img, (0, 0), 3)
        return cv2.addWeighted(img, 1.6, blur, -0.6, 0)
    if operation == "Canny edges":
        return cv2.Canny(gray, 60, 150)
    if operation == "Sobel edges":
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
        mag = cv2.magnitude(gx, gy)
        return cv2.convertScaleAbs(mag)
    if operation == "Otsu threshold":
        return cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    if operation == "Adaptive threshold":
        return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 5)
    if operation == "Morphological opening":
        mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    if operation == "FFT high-pass":
        f = np.fft.fftshift(np.fft.fft2(gray))
        h, w = gray.shape
        yy, xx = np.ogrid[:h, :w]
        radius = max(4, min(h, w) // 12)
        mask = ((yy - h // 2) ** 2 + (xx - w // 2) ** 2) >= radius**2
        result = np.abs(np.fft.ifft2(np.fft.ifftshift(f * mask)))
        return cv2.normalize(result, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return img


def extract_features(img: np.ndarray) -> dict[str, float]:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, w = gray.shape
    contours, _ = cv2.findContours(cv2.Canny(gray, 60, 150), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    areas = [cv2.contourArea(c) for c in contours]
    quantized = (gray // 16).astype(np.uint8)
    glcm = graycomatrix(quantized, [1], [0, np.pi/4, np.pi/2, 3*np.pi/4], levels=16, symmetric=True, normed=True)
    feats = {
        "width": float(w), "height": float(h), "aspect_ratio": float(w / max(h, 1)),
        "mean_brightness": float(gray.mean()), "brightness_std": float(gray.std()),
        "edge_density": float((cv2.Canny(gray, 60, 150) > 0).mean()),
        "contour_count": float(len(contours)), "largest_contour_area": float(max(areas, default=0)),
        "mean_hue": float(hsv[:, :, 0].mean()), "mean_saturation": float(hsv[:, :, 1].mean()),
    }
    for prop in ("contrast", "homogeneity", "energy", "correlation"):
        feats[f"glcm_{prop}"] = float(graycoprops(glcm, prop).mean())
    return feats


def dataset_workflow():
    st.markdown('''<div class="dataset-card"><div class="dataset-kicker">Dataset lab · segmentation</div><div class="dataset-title">Insect image analysis</div><div class="dataset-sub">4,949 annotated image and mask pairs · foreground/background</div></div>''', unsafe_allow_html=True)
    archive = st.file_uploader("Choose dataset ZIP", type=["zip"], key="dataset_zip", label_visibility="collapsed")
    if not archive:
        st.caption("Get the dataset ZIP from the Kaggle link below, then drop it here to start.")
        st.markdown("[Open Arthropodia dataset on Kaggle](https://www.kaggle.com/datasets/killa92/arthropodia-semantic-segmentation-dataset)")
        return
    import zipfile
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import confusion_matrix
    try:
        zf = zipfile.ZipFile(io.BytesIO(archive.getvalue()))
        members = [n for n in zf.namelist() if not n.endswith("/") and Path(n).suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}]
        mask_words = ("mask", "label", "gt", "annotation")
        masks = {}
        images = []
        for name in members:
            stem = Path(name).stem.lower()
            parent = Path(name).parent.name.lower()
            if any(w in parent or w in stem for w in mask_words):
                key = stem
                for suffix in ("_mask", "-mask", "_label", "-label", "_gt", "-gt", "_annotation"):
                    key = key.replace(suffix, "")
                masks.setdefault(key, name)
            else:
                images.append(name)
        pairs = []
        for name in images:
            key = Path(name).stem.lower()
            possible = [key, key.replace("_image", "").replace("-image", ""), key.replace("_img", "").replace("-img", "")]
            mask_name = next((masks[k] for k in possible if k in masks), None)
            if mask_name:
                pairs.append((name, mask_name))
        if not pairs:
            st.error(f"Found {len(images)} likely images and {len(masks)} likely masks, but no matching filename pairs. Check that image/mask basenames match and folders are named images and masks/labels.")
            return
        st.success(f"Found {len(pairs):,} paired image/mask files.")
        limit = st.slider("Maximum pairs to process in this run", 10, min(500, len(pairs)), min(100, len(pairs)), step=10)
        max_dim = st.select_slider("Resize longest edge for processing", options=[128, 192, 256, 384, 512], value=256)
        test_pct = st.slider("Held-out test percentage", 10, 40, 20)
        if not st.button("Run complete dataset workflow", type="primary"):
            return
        records = []
        progress = st.progress(0)
        for i, (imn, man) in enumerate(pairs[:limit]):
            try:
                bgr = cv2.imdecode(np.frombuffer(zf.read(imn), np.uint8), cv2.IMREAD_COLOR)
                m = cv2.imdecode(np.frombuffer(zf.read(man), np.uint8), cv2.IMREAD_GRAYSCALE)
                if bgr is None or m is None: continue
                h, w = bgr.shape[:2]
                scale = min(1, max_dim / max(h, w))
                size = (max(1, int(w*scale)), max(1, int(h*scale)))
                bgr = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA) if scale < 1 else bgr
                m = cv2.resize(m, size, interpolation=cv2.INTER_NEAREST)
                gt = (m > 127).astype(np.uint8)
                if gt.mean() > .8: gt = 1 - gt
                records.append((Path(imn).name, bgr, gt))
            except Exception:
                continue
            if i % 5 == 0: progress.progress((i+1)/min(limit, len(pairs)))
        progress.progress(1.0)
        if len(records) < 5:
            st.error("Need at least five successfully decoded image-mask pairs to create a train/test split.")
            return
        names = [r[0] for r in records]
        train_ids, test_ids = train_test_split(np.arange(len(records)), test_size=test_pct/100, random_state=42)
        def pixel_features(bgr):
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
            hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32) / 255
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)[:, :, None] / 255
            return np.concatenate([rgb, hsv, gray], axis=2)
        rng = np.random.default_rng(42)
        xs, ys = [], []
        for idx in train_ids:
            _, bgr, gt = records[idx]
            x = pixel_features(bgr).reshape(-1, 7)
            y = gt.ravel()
            take = rng.choice(len(y), min(4000, len(y)), replace=False)
            xs.append(x[take]); ys.append(y[take])
        clf = RandomForestClassifier(n_estimators=80, max_depth=16, min_samples_leaf=2, class_weight="balanced", n_jobs=-1, random_state=42)
        clf.fit(np.concatenate(xs), np.concatenate(ys))
        rows = []
        previews = []
        for idx in test_ids:
            name, bgr, gt = records[idx]
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            otsu = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1].astype(np.uint8)
            if np.mean(otsu) > .5: otsu = 1 - otsu
            pred = clf.predict(pixel_features(bgr).reshape(-1, 7)).reshape(gt.shape).astype(np.uint8)
            def scores(p):
                inter = int(np.logical_and(p == 1, gt == 1).sum())
                union = int(np.logical_or(p == 1, gt == 1).sum())
                dice = 2*inter / max(int(p.sum()+gt.sum()), 1)
                iou = inter / max(union, 1)
                return float(iou), float(dice), float((p == gt).mean())
            oi, od, oa = scores(otsu); ri, rd, ra = scores(pred)
            rows.append({"image": name, "Otsu IoU": oi, "Otsu Dice": od, "Otsu pixel accuracy": oa, "RandomForest IoU": ri, "RandomForest Dice": rd, "RandomForest pixel accuracy": ra})
            if len(previews) < 4: previews.append((name, bgr, gt, pred))
        result_df = pd.DataFrame(rows)
        st.subheader("Held-out evaluation")
        c1,c2,c3 = st.columns(3)
        c1.metric("Test pairs", len(rows)); c2.metric("RF mean IoU", f"{result_df['RandomForest IoU'].mean():.3f}"); c3.metric("RF mean Dice", f"{result_df['RandomForest Dice'].mean():.3f}")
        st.dataframe(result_df, use_container_width=True)
        st.download_button("Download per-image evaluation CSV", result_df.to_csv(index=False), "segmentation_evaluation.csv", "text/csv")
        st.caption("Baseline comparison: global Otsu threshold versus a pixel-level Random Forest trained on image-level train split and evaluated on held-out images. This is a lightweight classical baseline, not a deep neural network. Results depend on mask polarity and dataset split.")
        for name, bgr, gt, pred in previews:
            a,b,c = st.columns(3); a.image(bgr_to_rgb(bgr), caption=name, use_container_width=True); b.image(gt*255, caption="Ground truth mask", use_container_width=True); c.image(pred*255, caption="Random Forest prediction", use_container_width=True)
    except zipfile.BadZipFile:
        st.error("That file is not a valid ZIP archive.")
    except Exception as exc:
        st.error(f"Dataset processing failed: {exc}")


with st.sidebar:
    st.header("Image input")
    uploaded = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp"])
    st.caption("Images are processed in this session and are not saved to a server.")
    max_side = st.slider("Maximum image dimension", 256, 1600, 1000, 64)
    operation = st.selectbox("Processing operation", ["Original", "Grayscale", "Histogram equalization", "CLAHE contrast", "Gaussian smoothing", "Median denoising", "Sharpening", "Canny edges", "Sobel edges", "Otsu threshold", "Adaptive threshold", "Morphological opening", "FFT high-pass"])
    strength = st.slider("Filter strength", 1, 9, 2, help="Used by smoothing and median denoising.")

dataset_workflow()

if not uploaded:
    st.markdown("## Inchara")
    st.markdown("### MTech Data Science")
    st.markdown("**Project:** Intelligent Image Processing and Analysis System")
    st.markdown("**Subject:** Digital Image Processing")
    st.info("Upload an image in the sidebar to begin exploring the image-processing tools.")
    st.stop()

try:
    original_pil = Image.open(uploaded)
    original_pil.verify()
    uploaded.seek(0)
    original_pil = Image.open(uploaded).convert("RGB")
except Exception as exc:
    st.error(f"Could not read this image: {exc}")
    st.stop()

w0, h0 = original_pil.size
scale = min(1.0, max_side / max(w0, h0))
if scale < 1:
    original_pil = original_pil.resize((int(w0 * scale), int(h0 * scale)))
image = pil_to_bgr(original_pil)
result = process_image(image, operation, strength)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Image size", f"{image.shape[1]} × {image.shape[0]}")
m2.metric("File", uploaded.name[:22])
m3.metric("Colour channels", "3 (RGB)")
m4.metric("Operation", operation)

left, right = st.columns(2)
left.subheader("Original")
left.image(bgr_to_rgb(image), use_container_width=True)
right.subheader("Processed output")
right.image(bgr_to_rgb(result), use_container_width=True)
right.download_button("Download processed PNG", get_image_bytes(result), file_name=f"{Path(uploaded.name).stem}_{operation.lower().replace(' ', '-')}.png", mime="image/png")

tab1, tab2, tab3, tab4 = st.tabs(["Analysis", "Segmentation", "Features", "About & evaluation"])
with tab1:
    st.subheader("Intensity distribution")
    hist_col, fft_col = st.columns(2)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hist = cv2.calcHist([gray], [0], None, [64], [0, 256]).flatten()
    hist_col.line_chart(pd.DataFrame({"Pixel count": hist}))
    f = np.fft.fftshift(np.fft.fft2(gray))
    spectrum = np.log1p(np.abs(f))
    fft_col.image(cv2.normalize(spectrum, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8), caption="Log-magnitude DFT spectrum", use_container_width=True)
    st.caption("FFT high-pass output is available from the processing-operation selector. Use a varied, representative image set for meaningful evaluation.")
with tab2:
    st.subheader("Segmentation and morphology")
    method = st.selectbox("Mask method", ["Otsu", "Adaptive", "Canny", "HSV colour range"])
    if method == "Otsu":
        mask = process_image(image, "Otsu threshold", strength)
    elif method == "Adaptive":
        mask = process_image(image, "Adaptive threshold", strength)
    elif method == "Canny":
        mask = process_image(image, "Canny edges", strength)
    else:
        rgb = bgr_to_rgb(image)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        hue = st.slider("Hue centre", 0, 179, int(hsv[:, :, 0].mean()))
        tol = st.slider("Hue tolerance", 1, 60, 20)
        mask = cv2.inRange(hsv, np.array([max(0, hue-tol), 30, 30]), np.array([min(179, hue+tol), 255, 255]))
    morph = st.selectbox("Post-processing", ["None", "Opening", "Closing"])
    if morph != "None":
        op = cv2.MORPH_OPEN if morph == "Opening" else cv2.MORPH_CLOSE
        mask = cv2.morphologyEx(mask, op, np.ones((3, 3), np.uint8))
    st.image(mask, caption=f"{method} mask · {np.count_nonzero(mask) / mask.size:.1%} foreground", use_container_width=True)
    st.download_button("Download segmentation mask", get_image_bytes(mask), file_name="segmentation_mask.png", mime="image/png")
with tab3:
    st.subheader("Computed image descriptors")
    features = extract_features(image)
    st.dataframe(pd.DataFrame([features]).T.rename(columns={0: "Value"}), use_container_width=True)
    st.download_button("Download features as CSV", pd.DataFrame([features]).to_csv(index=False), file_name="image_features.csv", mime="text/csv")
    st.caption("GLCM texture descriptors are computed from a 16-level quantized grayscale image. These are descriptive features, not a trained classifier.")
with tab4:
    st.subheader("Scope and next step")
    st.write("This deployable starter implements image acquisition, enhancement, histogram/FFT analysis, segmentation, morphology, shape/texture/colour descriptors, and result export. A domain-specific classifier requires labelled training examples and should be added after selecting a dataset and target classes.")
    st.warning("For evaluation, keep a held-out test set and report metrics appropriate to the task (e.g. precision, recall, F1 and confusion matrix for classification; IoU/Dice for segmentation). Document dataset provenance, limitations and failure cases.")
    st.write("Suggested dataset source: choose a suitable labelled dataset from Kaggle or another source; verify its licence and class balance before use.")
    st.download_button("Download analysis summary (JSON)", json.dumps({"filename": uploaded.name, "dimensions": [int(image.shape[1]), int(image.shape[0])], "operation": operation, "features": features}, indent=2), file_name="analysis_summary.json", mime="application/json")
