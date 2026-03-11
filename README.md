# ♻ AI-Based Waste Classification for Decentralized Waste Processing Using Deep Learning

## 📌 Overview

This project presents an **AI-powered waste classification system** that helps improve decentralized waste processing and recycling.
Using **Deep Learning and Transfer Learning (MobileNetV2)**, the system automatically classifies waste images into five categories and suggests the appropriate recycling action.

The trained model is deployed through an **interactive Streamlit dashboard**, allowing users to upload images and instantly receive predictions.

---

## 🎯 Objectives

* Build an intelligent system to classify waste images automatically.
* Use **deep learning and transfer learning** to improve classification accuracy.
* Provide a simple **web interface for real-time predictions**.
* Encourage better **waste segregation and recycling practices**.

---

## 🗑 Waste Categories

The model classifies waste into the following categories:

* General Waste
* Glass
* Organic Waste
* Paper
* Plastic

---

## 🧠 Model Details

The system uses **MobileNetV2**, a lightweight Convolutional Neural Network (CNN) designed for image classification tasks.

### Model Architecture

MobileNetV2 → Global Average Pooling → Dense Layer → Dropout → Softmax Output

Key techniques used:

* **Transfer Learning**
* **Data Augmentation**
* **Fine-tuning of pretrained layers**

---

## 📊 Model Performance

| Metric              | Result |
| ------------------- | ------ |
| Training Accuracy   | ~94%   |
| Validation Accuracy | ~82%   |
| Test Accuracy       | ~80%   |

The model performs best on **organic and paper waste**, while plastic and general waste can occasionally be confused due to visual similarity.

---

## 🛠 Technologies Used

* Python
* TensorFlow / Keras
* MobileNetV2 (Deep Learning Model)
* OpenCV
* Streamlit
* Scikit-learn
* Matplotlib
* Seaborn
* NumPy

---

## 📂 Project Structure

```
waste-classifier
│
├── train.py
├── evaluate.py
├── app.py
├── requirements.txt
│
├── waste_model.keras
├── accuracy_graph.png
├── confusion_matrix.png
│
└── final_dataset
    ├── train
    ├── val
    └── test
```

---

## ⚙ Installation

### 1. Clone the Repository

```
git clone https://github.com/your-username/AI-Based-Waste-Classification-for-Decentralized-Waste-Processing.git
```

### 2. Navigate to the Project Folder

```
cd AI-Based-Waste-Classification-for-Decentralized-Waste-Processing
```

### 3. Create Virtual Environment

```
python -m venv venv
```

### 4. Activate Environment

Windows:

```
venv\Scripts\activate
```

### 5. Install Dependencies

```
pip install -r requirements.txt
```

---

## 🧪 Training the Model

Run the following command:

```
python train.py
```

This will generate:

* `waste_model.keras`
* `accuracy_graph.png`

---

## 📊 Model Evaluation

Run:

```
python evaluate.py
```

This produces:

* **Classification Report**
* `confusion_matrix.png`

---

## 🚀 Running the Application

Start the Streamlit dashboard:

```
streamlit run app.py
```

Open in browser:

```
http://localhost:8501
```

Upload a waste image and the system will:

1. Predict the waste category
2. Display prediction confidence
3. Suggest the correct recycling action

---

## 🖼 Example Output

**Predicted Class:** Glass
**Confidence:** 99%
**Recommended Action:** Send to glass recycling unit

---

## 🔮 Future Improvements

* Real-time webcam waste detection
* Integration with **smart IoT waste bins**
* Mobile application for waste classification
* Larger dataset for higher accuracy
* Cloud deployment for public access

---

## 👩‍💻 Author

**Srija Kandimalla**

