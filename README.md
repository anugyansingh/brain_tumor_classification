# 🧠 Brain Tumor Classification Using Deep Learning

An educational deep-learning project that classifies brain MRI images into four categories using Convolutional Neural Networks (CNN) and ResNet18 Transfer Learning.

## 📌 Project Overview

This project explores deep learning techniques for classifying brain MRI images into four dataset categories:

- Glioma
- Meningioma
- Normal
- Pituitary

Two models were developed and compared:
1. Custom Convolutional Neural Network (CNN)
2. ResNet18 using Transfer Learning

A Streamlit web application provides an interactive interface for uploading MRI images and viewing model predictions.

## 🚀 Technologies Used

- Python
- PyTorch
- Torchvision
- ResNet18
- CNN
- Streamlit
- NumPy
- Matplotlib
- Scikit-learn
- Pillow
- Git and GitHub

## 📊 Model Performance

| Model | Best Validation Accuracy |
|---|---:|
| Custom CNN | 76.41% |
| ResNet18 | 85.71% |

ResNet18 achieved a 9.30 percentage-point improvement over the custom CNN on the validation split.

## 🏗️ Project Structure

```text
brain_tumor_classification/
│
├── app.py
├── test_prediction.py
├── test_setup.py
│
├── src/
│   ├── model.py
│   ├── resnet_model.py
│   ├── train.py
│   ├── train_resnet.py
│   ├── evaluate.py
│   ├── evaluate_resnet.py
│   └── dataset_loader.py
│
├── models/
│   ├── best_model.pth
│   └── resnet18_best.pth
│
├── results/
│   ├── accuracy_curve.png
│   ├── loss_curve.png
│   └── resnet18_confusion_matrix.png
│
├── .gitignore
└── README.md
```

## ⚙️ Installation and Setup

Clone the repository:

```bash
git clone https://github.com/anugyansingh/brain_tumor_classification.git
cd brain_tumor_classification
```

Create and activate a virtual environment:

```bash
python -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
pip install torch torchvision streamlit numpy matplotlib scikit-learn pillow
```

## ▶️ Run the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal to access the application.

## 🧪 Model Training

To train the custom CNN:

```bash
python src/train.py
```

To train ResNet18:

```bash
python src/train_resnet.py
```

The dataset is not included in this repository. Place the dataset in the expected directory structure before training.

## 📈 Key Learning Outcomes

- Understanding CNN architecture and image classification.
- Implementing transfer learning with ResNet18.
- Working with PyTorch and Torchvision.
- Training and evaluating deep-learning models.
- Comparing model performance.
- Building an interactive ML application using Streamlit.

## ⚠️ Disclaimer

This project is developed for educational and academic purposes only. It is not clinically validated and must not be used for medical diagnosis, treatment decisions, or healthcare recommendations.

## 👨‍💻 Author

**Anugyan Singh**

B.Tech – Artificial Intelligence and Machine Learning

GitHub: [@anugyansingh](https://github.com/anugyansingh)