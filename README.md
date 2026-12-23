# PixelLab — AI Image Processing & Analysis

A deployable Streamlit starter for the DSC4019 mini-project. It provides image upload/validation, enhancement filters, histogram and FFT inspection, segmentation/morphology, shape/GLCM texture/colour features, and downloadable outputs.

## Run locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit. Upload a test image from the sidebar.

## Deploy on Streamlit Community Cloud

1. Create a GitHub repository and upload `app.py`, `requirements.txt`, and `README.md` from this folder.
2. Sign in at Streamlit Community Cloud and choose **Create app**.
3. Select the repository, branch, and `app.py` as the main file.
4. Deploy. No secrets or API keys are required for this starter.

## Dataset workflow

The app includes a dataset ZIP workflow for paired image/mask segmentation datasets. It detects matching image/mask filenames, resizes pairs, compares Otsu thresholding with a pixel-level Random Forest baseline, evaluates on held-out images using IoU, Dice and pixel accuracy, previews masks/predictions, and exports per-image metrics as CSV.

Selected dataset: [Arthropodia Insects Semantic Segmentation](https://www.kaggle.com/datasets/killa92/arthropodia-semantic-segmentation-dataset). Download the ZIP from Kaggle and upload it in the app's Dataset segmentation workflow. The dataset licence is CC BY-NC-SA 4.0; check its terms and provide attribution. The app does not download from Kaggle automatically and has no Kaggle credentials. To fit upload/memory limits, you may create a smaller ZIP subset containing matched files from the `images` and `labels` folders.

## Limitations

The Random Forest is a lightweight classical baseline, not a deep neural network. Results depend on mask encoding, filename pairing, image selection and split. Verify masks and metric calculations before presenting results; report the exact test subset and limitations.

## Evaluation ideas

- Compare original vs. enhanced images and show histogram/FFT outputs.
- For segmentation, use annotated masks and report Dice/IoU.
- For classification, report precision, recall, F1, confusion matrix, and test-set accuracy.
- Record dataset source, preprocessing, limitations and example failure cases.
