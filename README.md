# Watermark Removal with U-Net

**A model that takes a watermarked image and rebuilds the clean one.**

## Approach

- **U-Net**: the encoder reads the image, the decoder rebuilds it, and skip connections keep details
- Trained on pairs of watermarked and clean images at 128×128
- Early stopping and learning-rate reduction to limit overfitting

## Result

Validation mean absolute error of about **0.013** (pixel values from 0 to 1).

## Data

[Watermarked / Not Watermarked Images](https://www.kaggle.com/datasets/felicepollano/watermarked-not-watermarked-images)

## Run it

```bash
pip install -r requirements.txt
jupyter notebook lab_watermark_removal_unet.ipynb
```

Update the dataset paths before running. Academic project: use it only on images you have the right to edit.
