# U-Net Image Restoration : Watermark Removal

A TensorFlow/Keras implementation of **U-Net for image-to-image restoration**, trained to remove watermarks from images using paired watermarked and clean examples.

The model learns a pixel-level mapping from an input image containing a watermark to its corresponding watermark-free target.

## Overview

- Paired image-to-image training.
- U-Net encoder-decoder architecture with skip connections.
- RGB images resized to `128 × 128` and normalized to `[0, 1]`.
- Training monitored using validation loss and MAE.
- Visual comparison of input images, clean targets, and model predictions.

## Model Architecture

The network follows a U-Net architecture with four encoder blocks, a bottleneck, and four decoder blocks.

| Component | Configuration |
|---|---|
| Encoder | 64, 128, 256, 512 filters |
| Bottleneck | 1024 filters |
| Convolutions | Two 3 × 3 convolutions per block |
| Downsampling | Max pooling |
| Upsampling | UpSampling2D |
| Skip connections | Encoder features concatenated with decoder features |
| Output | 1 × 1 convolution, 3 channels, sigmoid activation |

### Training Configuration

| Parameter | Value |
|---|---|
| Input size | 128 × 128 × 3 |
| Optimizer | Adam |
| Learning rate | 0.0003 |
| Loss function | 0.7 × MSE + 0.3 × MAE |
| Batch size | 16 |
| Maximum epochs | 100 |
| Early stopping | Patience of 10 epochs |
| Learning rate reduction | Factor 0.2, patience of 5 |

## Dataset

The project uses the [Watermarked / Not Watermarked Images dataset](https://www.kaggle.com/datasets/felicepollano/watermarked-not-watermarked-images) from Kaggle.

The dataset is organized into paired watermarked and clean images:

- **Training:** 1,743 image pairs
- **Validation:** 107 image pairs

The dataset is not included in this repository. Download it from Kaggle and arrange the folders as follows:

```text
data/
└── wm-nowm/
    ├── train/
    │   ├── watermark/
    │   └── no-watermark/
    └── valid/
        ├── watermark/
        └── no-watermark/
```

Each watermarked image must have a corresponding clean image with the same filename.

## Workflow

1. Load matching watermarked and clean image pairs.
2. Resize images and normalize pixel values.
3. Build and compile the U-Net model.
4. Train the model using the paired images.
5. Monitor validation loss and MAE during training.
6. Visualize training curves and compare predictions against clean targets.
7. Save the trained model.

## Results

The notebook evaluates the model visually on validation examples, displaying:

- Original watermarked images.
- Corresponding clean target images.
- Images reconstructed by the trained U-Net.

Training and validation loss and MAE curves are also plotted to monitor the learning process.

## Installation and Usage

Clone the repository:

```bash
git clone https://github.com/SaraBerrazouane/unet-watermark-removal.git
cd unet-watermark-removal
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Download and arrange the dataset using the structure described above.

**Before running the notebook:** update `base_path` in the path configuration cell to point to your local `wm-nowm` dataset directory.

Launch Jupyter Notebook:

```bash
jupyter notebook lab_watermark_removal_unet.ipynb
```

Run the notebook cells to load the data, build the model, train it, and visualize the predictions.

## Project Structure

```text
unet-watermark-removal/
├── lab_watermark_removal_unet.ipynb
├── requirements.txt
└── README.md
```

The notebook contains the complete implementation, from data loading and preprocessing to model training and visual evaluation.

## Technologies

- Python
- TensorFlow / Keras
- U-Net
- NumPy
- Matplotlib
- Pillow
- Jupyter Notebook
