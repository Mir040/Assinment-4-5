# DDoS Attack Detection from Network Traffic Using Convolutional Neural Networks

## 1. Project Overview

This project implements a deep learning system that detects Distributed Denial of Service (DDoS) attacks by transforming network traffic data into images and training a Convolutional Neural Network (CNN) to classify them.

Instead of manually engineering complex cybersecurity rules, the system allows a CNN to automatically learn hidden patterns in network flow behavior by treating each network record as a grayscale image.

---

## 2. Dataset Description

The dataset used in this project is:

**Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv**

It contains network flow records captured from real traffic. Each row represents one network flow and includes:

- Flow duration  
- Packet sizes  
- Byte rates  
- Header information  
- Various statistical traffic features  
- A label indicating whether the traffic is **Benign** or part of a **DDoS attack**

---

## 3. Data Preprocessing

Before training the neural network, the dataset is cleaned and prepared:

1. Infinite values are replaced with NaN values.
2. Rows containing missing values are removed.
3. The label column is separated from the features.
4. Labels are encoded numerically (e.g., 0 = Benign, 1 = DDoS).
5. Feature values are scaled to the range **0–255** using Min-Max normalization.

Scaling to this range allows feature values to be interpreted as grayscale pixel intensities.

---

## 4. Converting Network Traffic to Images

### 4.1 Concept

A grayscale image is simply a matrix of numbers between 0 and 255. Since a network flow is also a vector of numerical values, we can reinterpret it as an image.

Thus, we transform a cybersecurity problem into a computer vision problem.

### 4.2 Conversion Process

Each row of the dataset is converted into a 2D grayscale image using the following steps:

1. Take all numerical features of one network flow.
2. Normalize the values into the range 0–255.
3. Arrange the values row-by-row into a square matrix (32×32 pixels).
4. If there are fewer values than pixels, the remaining pixels are padded with zeros.
5. The result is a grayscale image representing that network flow.

This transformation can be summarized as:

**Network Feature Vector → Pixel Intensity Values → Grayscale Image**

This allows CNNs to discover spatial patterns that distinguish normal traffic from DDoS attacks.

---

## 5. Convolutional Neural Network Architecture

The CNN model used in this project consists of the following layers:

1. **Input Layer** – Accepts 32×32 grayscale images  
2. **Conv2D Layer (32 filters, 3×3 kernel)** + ReLU  
3. **MaxPooling Layer (2×2)**  
4. **Conv2D Layer (64 filters, 3×3 kernel)** + ReLU  
5. **MaxPooling Layer (2×2)**  
6. **Conv2D Layer (128 filters, 3×3 kernel)** + ReLU  
7. **Flatten Layer** – Converts feature maps into a 1D vector  
8. **Dense Layer (128 neurons)** + ReLU  
9. **Output Layer (1 neuron)** + Sigmoid activation  

The sigmoid function is used because this is a **binary classification** problem.

---

## 6. Model Training

The model is trained using:

- **Optimizer:** Adam  
- **Loss Function:** Binary Crossentropy  
- **Batch Size:** 32  
- **Epochs:** 10  

The dataset is split into training and testing sets to evaluate the model’s performance on unseen data.

---

## 7. Model Evaluation

The performance of the CNN is evaluated using:

- Accuracy  
- Precision  
- Recall  
- F1-score  
- Confusion Matrix  

These metrics measure how effectively the model distinguishes between benign traffic and DDoS attack traffic.

---

## 8. Model Explainability Using Grad-CAM

To understand how the CNN makes its decisions, a Grad-CAM heatmap is generated.

### 8.1 Theory

1. The last convolutional layer produces multiple feature maps.
2. The gradient of the model’s output (DDoS probability) is calculated with respect to these feature maps.
3. These gradients represent the importance of each feature map.
4. A weighted sum of the feature maps is computed to create a heatmap.
5. Regions with higher intensity indicate areas of the image that strongly influenced the attack classification.

### 8.2 Interpretation

The heatmap highlights which patterns in the transformed network traffic image were most important for detecting a DDoS attack. This provides insight into the model’s decision-making process.

---

## 9. Conclusion

This project demonstrates that network traffic data can be successfully transformed into images and analyzed using Convolutional Neural Networks. Even though the transformation reduces some raw detail, the CNN can still learn meaningful behavioral patterns that distinguish DDoS attacks from normal traffic.

This approach combines cybersecurity and deep learning to build an intelligent and automated intrusion detection system.
