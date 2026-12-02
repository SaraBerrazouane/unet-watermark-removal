# U-Net Watermark Removal

Keras/TensorFlow implementation of a U-Net that removes watermarks from images. The model is trained on paired images (watermarked input, clean target) and evaluated visually on a held-out validation set.

## Method

- Input and output: 128 x 128 x 3 RGB images, pixel values scaled to [0, 1]
- Encoder: 4 blocks of two 3x3 convolutions (64, 128, 256, 512 filters), max pooling, dropout 0.2
- Bottleneck: two 3x3 convolutions with 1024 filters, dropout 0.3
- Decoder: 4 upsampling blocks with skip connections from the encoder
- Output: 1x1 convolution with 3 channels and sigmoid activation
- Loss: 0.7 x MSE + 0.3 x MAE
- Optimizer: Adam, learning rate 3e-4, with EarlyStopping (patience 10) and ReduceLROnPlateau (factor 0.2, patience 5)
- Training: batch size 16, up to 100 epochs

## Dataset

[Watermarked / Not Watermarked Images](https://www.kaggle.com/datasets/felicepollano/watermarked-not-watermarked-images) (Kaggle). The data is not redistributed here. Download it and arrange it as follows (1743 training pairs, 107 validation pairs were used):

```
data/wm-nowm/
  train/watermark/       train/no-watermark/
  valid/watermark/       valid/no-watermark/
```

Watermarked and clean images must share the same file name. To use another location, set the `DATA_DIR` environment variable.

## Usage

```bash
pip install -r requirements.txt
jupyter notebook lab_watermark_removal_unet.ipynb
```

The notebook loads the pairs, builds and trains the U-Net, saves the model as `watermark_remover_model.keras`, plots the loss and MAE curves, and shows predictions on validation images.

## Files

- `lab_watermark_removal_unet.ipynb`: full pipeline (data loading, model, training, evaluation)
- `requirements.txt`: Python dependencies
