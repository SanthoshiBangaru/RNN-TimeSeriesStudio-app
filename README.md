# 🧠 RNN Time Series Studio

A professional Streamlit app for training and evaluating Recurrent Neural Networks (RNN, LSTM, GRU) on time series data — **built entirely with NumPy**, no heavy ML frameworks required.

---

## 📁 Project Structure

```
rnn_app/
├── app.py              # Main Streamlit application
├── styles.css          # Custom dark-theme CSS
├── requirements.txt    # Python dependencies
├── README.md           # This file
└── data/
    └── stock_data.csv  # Built-in sample dataset (500 days of OHLCV)
```

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the app
```bash
streamlit run app.py
```

The app opens at `http://localhost:8501`

---

## ☁️ Deploy to Streamlit Cloud (Free)

1. Push this folder to a **GitHub repository**
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in
3. Click **New app** → select your repo → set `app.py` as the main file
4. Click **Deploy** — done in ~2 minutes!

---

## 🎯 Features

| Feature | Details |
|---|---|
| **Architectures** | Vanilla RNN, LSTM, GRU |
| **Dataset** | Built-in stock data or upload any CSV |
| **Data Explorer** | Preview, stats, distribution, rolling average |
| **Training** | Live loss curve, progress bar, epoch logs |
| **Results** | Predictions vs Actuals, residuals, R², RMSE, MAE, MAPE |
| **Report** | Downloadable `.txt` model report |
| **UI** | Professional dark theme, fully responsive |

---

## ⚙️ Hyperparameters

| Parameter | Range | Description |
|---|---|---|
| Sequence Length | 5–60 | Number of past timesteps as input |
| Hidden Units | 16–128 | RNN hidden layer size |
| Epochs | 5–100 | Training iterations |
| Learning Rate | 0.0005–0.01 | Gradient descent step size |
| Train Split | 50–90% | Fraction of data used for training |

---

## 📊 Dataset Format (for CSV upload)

Your CSV should have at least one **numeric column** to use as the target:

```
Date,Close,Volume,Open,High,Low
2020-01-01,100.25,6026,100.95,101.42,99.24
...
```

---

## 🛠️ Built With

- **Streamlit** — web app framework
- **NumPy** — RNN/LSTM/GRU implemented from scratch (BPTT)
- **Pandas** — data handling
- **Plotly** — interactive charts
- **CSS** — custom dark glassmorphism theme

---

## 👩‍💻 Author

Built for the AIDL Lab — Section CSM-C
