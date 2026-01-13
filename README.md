# Fashion MNIST CNN Classification

This Jupyter notebook implements and evaluates Convolutional Neural Network (CNN) models for classifying the Fashion MNIST dataset, achieving up to 98.91% training accuracy and 91.21% test accuracy with optimized CNN architectures.

## Features
- Loads and preprocesses Fashion MNIST dataset (60,000 training images, 10,000 test images of 28x28 grayscale clothing items)
- Implements baseline dense neural network and CNN models using TensorFlow/Keras
- Performs hyperparameter tuning via GridSearchCV (epochs: 5-15, batch sizes: 16-64)
- Visualizes predictions, training history, and sample images with confidence scores
- CNN model: Conv2D (32 filters, 3x3), MaxPooling2D, Flatten, Dense layers; trained 15 epochs with batch size 16

## Results
| Model Type      | Training Accuracy | Test Accuracy |
|----------------|-------------------|---------------|
| Dense NN       | ~91%             | 88.41%       |
| CNN (Optimized)| 98.91%           | 91.21%       |

**Best hyperparameters:** batch_size=16, epochs=15

## Requirements
- Python 3.8+
- TensorFlow/Keras
- Scikit-learn
- Matplotlib
- NumPy, Pandas

```bash
pip install tensorflow scikit-learn matplotlib numpy pandas
```
## Usage

- Open `mnist_cnn.ipynb` in Jupyter
- Run cells sequentially to load data, train models, and view results
- Experiment with `create_conv_model()` for custom CNN architectures

## Dataset

Fashion MNIST: 10 classes (T-Shirt, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle Boot)

## Structure

mnist_cnn/
├── mnist_cnn.ipynb          # Main notebook
├── README.md               # This file
└── models/                 # Saved models (generated)
