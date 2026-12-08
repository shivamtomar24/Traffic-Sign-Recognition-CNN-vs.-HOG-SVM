# Traffic Sign Recognition: CNN vs. HOG-SVM

A computer-vision project that compares a deep-learning Convolutional Neural Network (CNN) with classical HOG-SVM pipelines for classifying **43 traffic-sign classes**.

## Project Overview

This project explores two approaches to traffic-sign recognition:

1. **CNN:** learns image features directly from normalized 32 × 32 RGB images.
2. **HOG-SVM:** converts images to grayscale, extracts Histogram of Oriented Gradients features, scales them, and evaluates linear and RBF Support Vector Machines.

The notebook also includes training curves, confusion matrices, sample CNN predictions, a classification report, and an optional SVM hyperparameter-tuning function.

## Key Features

- Automatic dataset download with KaggleHub
- Training, validation, and test split loading from pickle files
- RGB normalization for CNN training
- CNN training with TensorFlow/Keras
- Accuracy and loss visualization
- CNN confusion matrix and sample predictions
- Grayscale conversion with OpenCV
- Histogram equalization, Gaussian blur, and normalization
- HOG feature extraction with scikit-image
- Linear and RBF SVM comparison
- Feature scaling with StandardScaler
- Per-class classification report
- Optional GridSearchCV hyperparameter tuning
- Direct CNN versus SVM accuracy comparison

## Dataset

The project downloads the Kaggle dataset:

`valentynsichkar/traffic-signs-preprocessed`

Expected files:

- `train.pickle`
- `valid.pickle`
- `test.pickle`

Each split contains 32 × 32 traffic-sign images and integer class labels. The downloaded dataset should not be committed to this repository.

## Model Approaches

### 1. Convolutional Neural Network

The CNN contains:

- Conv2D: 32 filters, 3 × 3, ReLU
- MaxPooling2D: 2 × 2
- Conv2D: 64 filters, 3 × 3, ReLU
- MaxPooling2D: 2 × 2
- Conv2D: 128 filters, 3 × 3, ReLU
- Flatten
- Dense: 128 units, ReLU
- Dropout: 0.4
- Dense: 43 units, Softmax

Training configuration:

- Optimizer: Adam
- Loss: Sparse categorical cross-entropy
- Epochs: 10
- Batch size: 64

The notebook records a CNN test accuracy of **0.9477 (94.77%)** in the comparison section.

### 2. HOG + SVM

The classical pipeline includes:

1. RGB-to-grayscale conversion
2. Histogram equalization
3. Gaussian blur
4. Image normalization
5. HOG feature extraction
6. Standard feature scaling
7. Linear and RBF SVM training
8. Validation and test evaluation

The notebook selects the better SVM based on test accuracy and compares it with the CNN result.

> For rigorous model selection, choose the best model using validation accuracy and report test accuracy only once at the end. Selecting the best model using test accuracy can produce an optimistic evaluation.

## Visual Evaluation

The notebook generates:

- CNN training and validation accuracy curves
- CNN training and validation loss curves
- CNN confusion matrix
- Ten sample CNN predictions
- Confusion matrix for the selected SVM
- Detailed SVM classification report

## Repository Structure

```text
traffic-sign-recognition-cnn-vs-hog-svm/
├── ImageProcessing.ipynb
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
└── GITHUB_SETUP.md
```

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/traffic-sign-recognition-cnn-vs-hog-svm.git
cd traffic-sign-recognition-cnn-vs-hog-svm
python -m venv .venv
```

Activate the virtual environment and install dependencies:

```bash
pip install -r requirements.txt
```

Then launch Jupyter:

```bash
jupyter notebook
```

Open `ImageProcessing.ipynb` and run the cells in order.

## Portability Fix

Replace the hard-coded cache path:

```python
BASE = "/root/.cache/kagglehub/datasets/valentynsichkar/traffic-signs-preprocessed/versions/2"
```

with:

```python
BASE = path
```

This uses the location returned by KaggleHub and avoids depending on a specific cache directory or dataset version.

## Recommended Code Corrections

### Select the SVM using validation accuracy

The current comparison updates `best_model` using test accuracy. Use validation accuracy instead, then evaluate the selected model on the test set.

### Remove unused imports and definitions

The notebook imports Pandas but does not use it. It also defines a polynomial SVM without training or evaluating it. Remove these items or include the polynomial model in the comparison.

### Avoid duplicate preprocessing

Grayscale conversion and several imports appear more than once. Combining them into one pipeline will make the notebook easier to read and reproduce.

### Treat tuning as optional

Grid search can be computationally expensive. The supplied function limits tuning to the first 10,000 training samples, but that subset may not preserve the class distribution. A stratified subset would be safer.

## Results

| Method | Test accuracy |
|---|---:|
| CNN | 94.77% |
| Best HOG-SVM | Produced when the notebook is run |

Add the final SVM value after running all cells successfully.

## Possible Extensions

- Add class names for all 43 labels
- Plot correctly and incorrectly classified examples
- Add data augmentation to the CNN
- Use early stopping and model checkpointing
- Save the CNN, SVM, and scaler artifacts
- Add precision, recall, and F1 comparisons for both approaches
- Make training reproducible with fixed random seeds
- Add an inference function for external images
- Move reusable preprocessing and modeling code into Python modules

## Technologies

- Python
- TensorFlow / Keras
- scikit-learn
- scikit-image
- OpenCV
- NumPy
- Matplotlib
- Seaborn
- KaggleHub
- Jupyter Notebook

## License

This project includes an MIT license template. Replace `YOUR NAME` in `LICENSE` before publishing.

## Acknowledgments

The project uses the `traffic-signs-preprocessed` dataset downloaded through KaggleHub.
