# Fashion MNIST Classification using CNN with TensorFlow/Keras

This repository contains a convolutional neural network (CNN) built in TensorFlow and Keras to classify images of clothing from the **Fashion MNIST** dataset.

## Project Overview
The Fashion MNIST dataset consists of 70,000 grayscale images of 28x28 pixels each, divided into 10 classes of fashion items. The dataset is split into 60,000 training images and 10,000 testing images.

### Classes
* `0`: T-shirt/top
* `1`: Trouser
* `2`: Pullover
* `3`: Dress
* `4`: Coat
* `5`: Sandal
* `6`: Shirt
* `7`: Sneaker
* `8`: Bag
* `9`: Ankle boot

---

## Model Architecture
The model is a sequential Convolutional Neural Network (CNN) configured as follows:
1. **Conv2D**: 32 filters, 3x3 kernel, ReLU activation (Input Shape: 28x28x1)
2. **MaxPooling2D**: 2x2 pool size
3. **Conv2D**: 64 filters, 3x3 kernel, ReLU activation
4. **MaxPooling2D**: 2x2 pool size
5. **Conv2D**: 64 filters, 3x3 kernel, ReLU activation
6. **Flatten**: Flattens the 3D output to 1D
7. **Dense**: 64 units, ReLU activation
8. **Dense**: 10 output logits

---

## Training & Evaluation
* **Optimizer**: Adam
* **Loss**: Sparse Categorical Crossentropy (from logits)
* **Epochs**: 5

### Results
* **Training Accuracy**: ~91.98%
* **Validation Accuracy**: ~89.77%
* **Test Loss**: 0.288

---

## Setup and Usage

### Prerequisites
Make sure you have the following packages installed:
```bash
pip install tensorflow numpy opencv-python pillow matplotlib
```

### Model Inference
You can use the trained model saved as `trained_fashion_mnist_model.h5` to classify any custom fashion images:

```python
import tensorflow as tf
import numpy as np
from PIL import Image

# Load the model
model = tf.keras.models.load_model('trained_fashion_mnist_model.h5')
class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat', 'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

# Preprocess custom image
def preprocess_image(image_path):
    img = Image.open(image_path).resize((28, 28)).convert('L')
    img_array = np.array(img) / 255.0
    return img_array.reshape((1, 28, 28, 1))

# Run prediction
img_array = preprocess_image('path_to_your_image.png')
result = model.predict(img_array)
predicted_class = np.argmax(result)
print(f"Prediction: {class_names[predicted_class]}")
```
