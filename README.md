# LSTM-based Anomaly Detection for Time Series Data

## Overview
This project implements an **LSTM Autoencoder–based anomaly detection system** for **multivariate time-series sensor data**.  
The model learns normal behavior patterns and detects anomalies using **reconstruction error**.  
An interactive **Streamlit dashboard** is used to visualize anomaly scores and detected anomalies.

---

## Technologies
- Python  
- TensorFlow / Keras  
- pandas, NumPy  
- scikit-learn  
- Streamlit  
- Jupyter Notebook  

---

## Dataset
- **NASA CMAPSS Turbofan Engine Degradation Dataset (FD001)**
- Multivariate sensor data collected over engine life cycles
- Commonly used for predictive maintenance research

---

## Methodology
1. Data preprocessing and normalization  
2. Sliding window sequence generation  
3. LSTM autoencoder training for sequence reconstruction  
4. Anomaly scoring using reconstruction error  
5. Threshold-based anomaly detection  
6. Evaluation using Precision and Recall  
7. Visualization using Streamlit  

---

## Results
- Successfully identifies anomalous patterns in sensor data  
- Detects early degradation trends before engine failure  
- Interactive dashboard enables clear anomaly inspection  

---

## How to Run
```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
