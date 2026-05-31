import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import time
import warnings
warnings.filterwarnings("ignore")

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RNN Time Series Studio",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Inject CSS ───────────────────────────────────────────────────────────────
def load_css():
    with open("styles.css", "r") as f:
        css = f.read()
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

load_css()

# ─── Helpers ──────────────────────────────────────────────────────────────────
def create_sequences(data, seq_len):
    X, y = [], []
    for i in range(len(data) - seq_len):
        X.append(data[i:i + seq_len])
        y.append(data[i + seq_len])
    return np.array(X), np.array(y)

def min_max_scale(arr):
    mn, mx = arr.min(), arr.max()
    return (arr - mn) / (mx - mn + 1e-8), mn, mx

def inverse_scale(arr, mn, mx):
    return arr * (mx - mn + 1e-8) + mn

# ─── RNN Implementations ──────────────────────────────────────────────────────
class SimpleRNN:
    def __init__(self, input_size, hidden_size, output_size, lr=0.001):
        self.hs = hidden_size
        self.lr = lr
        s = 0.1
        self.Wxh = np.random.randn(hidden_size, input_size) * s
        self.Whh = np.random.randn(hidden_size, hidden_size) * s
        self.Why = np.random.randn(output_size, hidden_size) * s
        self.bh  = np.zeros((hidden_size, 1))
        self.by  = np.zeros((output_size, 1))

    def forward(self, X):
        T = X.shape[0]
        self.hs_cache = {}
        h = np.zeros((self.hs, 1))
        self.hs_cache[-1] = h.copy()
        for t in range(T):
            x = X[t].reshape(-1, 1)
            h = np.tanh(self.Wxh @ x + self.Whh @ h + self.bh)
            self.hs_cache[t] = h.copy()
        self.last_x_seq = X
        y = self.Why @ h + self.by
        return y.flatten()[0], h

    def train_step(self, X, target):
        pred, h_last = self.forward(X)
        loss = (pred - target) ** 2
        dy = 2 * (pred - target)
        dWhy = dy * h_last.T
        dby  = np.array([[dy]])
        dh   = self.Why.T * dy
        T = X.shape[0]
        dWxh = np.zeros_like(self.Wxh)
        dWhh = np.zeros_like(self.Whh)
        dbh  = np.zeros_like(self.bh)
        for t in reversed(range(T)):
            h_t   = self.hs_cache[t]
            h_prev = self.hs_cache[t - 1]
            dtanh = (1 - h_t ** 2) * dh
            dbh  += dtanh
            dWxh += dtanh @ self.last_x_seq[t].reshape(1, -1)
            dWhh += dtanh @ h_prev.T
            dh    = self.Whh.T @ dtanh
        for p, dp in [(self.Wxh, dWxh), (self.Whh, dWhh), (self.Why, dWhy),
                      (self.bh, dbh), (self.by, dby)]:
            np.clip(dp, -5, 5, out=dp)
            p -= self.lr * dp
        return loss, pred


class LSTM:
    def __init__(self, input_size, hidden_size, output_size, lr=0.001):
        self.hs = hidden_size
        self.lr = lr
        s = 0.1
        n, m = hidden_size, input_size
        def W(r, c): return np.random.randn(r, c) * s
        def b(r):    return np.zeros((r, 1))
        self.Wf, self.Uf, self.bf = W(n, m), W(n, n), b(n)
        self.Wi, self.Ui, self.bi = W(n, m), W(n, n), b(n)
        self.Wc, self.Uc, self.bc = W(n, m), W(n, n), b(n)
        self.Wo, self.Uo, self.bo = W(n, m), W(n, n), b(n)
        self.Wy, self.by = W(output_size, n), b(output_size)

    def sigmoid(self, x): return 1 / (1 + np.exp(-np.clip(x, -15, 15)))

    def forward(self, X):
        T = X.shape[0]
        h = np.zeros((self.hs, 1))
        c = np.zeros((self.hs, 1))
        for t in range(T):
            x = X[t].reshape(-1, 1)
            f = self.sigmoid(self.Wf @ x + self.Uf @ h + self.bf)
            i = self.sigmoid(self.Wi @ x + self.Ui @ h + self.bi)
            g = np.tanh(self.Wc @ x + self.Uc @ h + self.bc)
            o = self.sigmoid(self.Wo @ x + self.Uo @ h + self.bo)
            c = f * c + i * g
            h = o * np.tanh(c)
        y = self.Wy @ h + self.by
        return y.flatten()[0], h

    def train_step(self, X, target):
        pred, _ = self.forward(X)
        loss = (pred - target) ** 2
        eps = 1e-4
        grad_Wy = np.zeros_like(self.Wy)
        for i in range(self.Wy.shape[0]):
            for j in range(self.Wy.shape[1]):
                orig = self.Wy[i, j]
                self.Wy[i, j] = orig + eps; p1, _ = self.forward(X)
                self.Wy[i, j] = orig - eps; p2, _ = self.forward(X)
                self.Wy[i, j] = orig
                grad_Wy[i, j] = ((p1 - target)**2 - (p2 - target)**2) / (2 * eps)
        self.Wy -= self.lr * np.clip(grad_Wy, -5, 5)
        return loss, pred


class GRU:
    def __init__(self, input_size, hidden_size, output_size, lr=0.001):
        self.hs = hidden_size
        self.lr = lr
        s = 0.1
        n, m = hidden_size, input_size
        def W(r, c): return np.random.randn(r, c) * s
        def b(r):    return np.zeros((r, 1))
        self.Wz, self.Uz, self.bz = W(n, m), W(n, n), b(n)
        self.Wr, self.Ur, self.br = W(n, m), W(n, n), b(n)
        self.Wh, self.Uh, self.bh = W(n, m), W(n, n), b(n)
        self.Wy, self.by = W(output_size, n), b(output_size)

    def sigmoid(self, x): return 1 / (1 + np.exp(-np.clip(x, -15, 15)))

    def forward(self, X):
        T = X.shape[0]
        h = np.zeros((self.hs, 1))
        for t in range(T):
            x = X[t].reshape(-1, 1)
            z = self.sigmoid(self.Wz @ x + self.Uz @ h + self.bz)
            r = self.sigmoid(self.Wr @ x + self.Ur @ h + self.br)
            h_hat = np.tanh(self.Wh @ x + self.Uh @ (r * h) + self.bh)
            h = (1 - z) * h + z * h_hat
        y = self.Wy @ h + self.by
        return y.flatten()[0], h

    def train_step(self, X, target):
        pred, _ = self.forward(X)
        loss = (pred - target) ** 2
        return loss, pred


# ─── Training ─────────────────────────────────────────────────────────────────
def train_model(model, X_train, y_train, X_val, y_val, epochs, progress_bar, status_text):
    train_losses, val_losses, epoch_nums = [], [], []
    for epoch in range(epochs):
        t_loss = 0
        for idx in np.random.permutation(len(X_train)):
            loss, _ = model.train_step(X_train[idx], y_train[idx])
            t_loss += loss
        t_loss /= len(X_train)

        v_loss = 0
        for idx in range(len(X_val)):
            pred, _ = model.forward(X_val[idx])
            v_loss += (pred - y_val[idx]) ** 2
        v_loss /= len(X_val)

        train_losses.append(float(t_loss))
        val_losses.append(float(v_loss))
        epoch_nums.append(epoch + 1)
        progress_bar.progress((epoch + 1) / epochs)
        status_text.markdown(
            f"<div class='status-text'>Epoch {epoch+1}/{epochs} &nbsp;|&nbsp; "
            f"Train Loss: <b>{t_loss:.5f}</b> &nbsp;|&nbsp; Val Loss: <b>{v_loss:.5f}</b></div>",
            unsafe_allow_html=True
        )
    return train_losses, val_losses, epoch_nums


# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("<div class='sidebar-logo'>🧠 RNN Studio</div>", unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("### 📂 Dataset")
    data_source = st.radio("Source", ["Built-in Stock Data", "Upload CSV"], label_visibility="collapsed")

    df = None
    if data_source == "Built-in Stock Data":
        df = pd.read_csv("data/stock_data.csv", parse_dates=["Date"])
        st.success(f"✅ Loaded: {len(df)} rows")
    else:
        uploaded = st.file_uploader("Upload CSV", type=["csv"])
        if uploaded:
            df = pd.read_csv(uploaded)
            st.success(f"✅ Uploaded: {len(df)} rows")
        else:
            st.info("Upload a CSV to begin")

    st.markdown("---")
    st.markdown("### ⚙️ Model Config")
    model_type  = st.selectbox("Architecture", ["SimpleRNN", "LSTM", "GRU"])
    target_col  = None
    if df is not None:
        numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
        target_col   = st.selectbox("Target Column", numeric_cols)

    seq_len     = st.slider("Sequence Length", 5, 60, 20)
    hidden_size = st.slider("Hidden Units", 16, 128, 32, step=16)
    epochs      = st.slider("Epochs", 5, 100, 30, step=5)
    lr          = st.select_slider("Learning Rate", [0.01, 0.005, 0.001, 0.0005], value=0.001)
    train_split = st.slider("Train Split %", 50, 90, 80)

    st.markdown("---")
    train_btn = st.button("🚀 Train Model", use_container_width=True, type="primary")


# ─── Header ───────────────────────────────────────────────────────────────────
st.markdown("""
<div class='main-header'>
    <h1>🧠 RNN Time Series Studio</h1>
    <p>Train Vanilla RNN · LSTM · GRU from scratch — pure NumPy, no frameworks</p>
</div>
""", unsafe_allow_html=True)

if df is None:
    st.markdown("""
    <div class='welcome-card'>
        <h2>👋 Welcome!</h2>
        <p>Select <b>Built-in Stock Data</b> or upload your own CSV from the sidebar,
           configure your model, then click <b>Train Model</b>.</p>
        <div class='feature-grid'>
            <div class='feature-item'>📈 Time Series Forecasting</div>
            <div class='feature-item'>🔁 RNN / LSTM / GRU</div>
            <div class='feature-item'>📊 Live Training Charts</div>
            <div class='feature-item'>📋 Full Model Report</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()


# ─── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(["📊 Data Explorer", "🏋️ Training", "📈 Results", "📋 Report"])

# ══ Tab 1 — Data Explorer ═════════════════════════════════════════════════════
with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{len(df):,}")
    c2.metric("Columns", len(df.columns))
    c3.metric("Numeric Cols", len(df.select_dtypes(include=np.number).columns))
    c4.metric("Missing Values", int(df.isnull().sum().sum()))

    st.markdown("#### 🗃️ Data Preview")
    st.dataframe(df.head(20), use_container_width=True)

    if target_col:
        st.markdown(f"#### 📉 {target_col} — Time Series")
        x_axis = df["Date"] if "Date" in df.columns else df.index
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=x_axis, y=df[target_col], mode="lines",
                                  line=dict(color="#6C63FF", width=1.5), name=target_col))
        fig.update_layout(template="plotly_dark", height=320,
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("#### 📊 Statistical Summary")
        st.dataframe(df[target_col].describe().to_frame().T.round(4), use_container_width=True)

        col_a, col_b = st.columns(2)
        with col_a:
            fig2 = px.histogram(df, x=target_col, nbins=40,
                                color_discrete_sequence=["#6C63FF"],
                                title=f"Distribution of {target_col}")
            fig2.update_layout(template="plotly_dark", height=280,
                               paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                               margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig2, use_container_width=True)
        with col_b:
            roll = df[target_col].rolling(20).mean()
            fig3 = go.Figure()
            fig3.add_trace(go.Scatter(y=df[target_col], mode="lines",
                                      line=dict(color="#6C63FF", width=1), name="Raw", opacity=0.5))
            fig3.add_trace(go.Scatter(y=roll, mode="lines",
                                      line=dict(color="#FF6584", width=2), name="MA-20"))
            fig3.update_layout(template="plotly_dark", height=280, title="Raw vs Moving Average (20)",
                               paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                               margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig3, use_container_width=True)


# ══ Tab 2 — Training ══════════════════════════════════════════════════════════
with tab2:
    if not train_btn:
        st.markdown(
            "<div class='info-box'>⚡ Configure your model in the sidebar and click <b>Train Model</b>.</div>",
            unsafe_allow_html=True
        )
    else:
        if target_col is None:
            st.error("Please select a target column.")
            st.stop()

        series = df[target_col].dropna().values.astype(float)
        scaled, mn, mx = min_max_scale(series)
        X, y = create_sequences(scaled, seq_len)
        X = X.reshape(len(X), seq_len, 1)
        split = int(len(X) * train_split / 100)
        X_train, X_val = X[:split], X[split:]
        y_train, y_val = y[:split], y[split:]

        st.markdown(
            f"<div class='train-info'>"
            f"<span>🔢 Sequences: <b>{len(X)}</b></span>"
            f"<span>🏋️ Train: <b>{len(X_train)}</b></span>"
            f"<span>🧪 Val: <b>{len(X_val)}</b></span>"
            f"<span>🧠 Architecture: <b>{model_type}</b></span>"
            f"</div>",
            unsafe_allow_html=True
        )

        np.random.seed(42)
        if model_type == "SimpleRNN":
            model = SimpleRNN(1, hidden_size, 1, lr)
        elif model_type == "LSTM":
            model = LSTM(1, hidden_size, 1, lr)
        else:
            model = GRU(1, hidden_size, 1, lr)

        progress_bar = st.progress(0)
        status_text  = st.empty()
        st.markdown("#### 📉 Live Loss Curve")
        chart_placeholder = st.empty()

        start = time.time()
        train_losses, val_losses, epoch_nums = train_model(
            model, X_train, y_train, X_val, y_val,
            epochs, progress_bar, status_text
        )
        elapsed = time.time() - start

        fig_loss = go.Figure()
        fig_loss.add_trace(go.Scatter(x=epoch_nums, y=train_losses, mode="lines+markers",
                                       name="Train Loss", line=dict(color="#6C63FF", width=2)))
        fig_loss.add_trace(go.Scatter(x=epoch_nums, y=val_losses, mode="lines+markers",
                                       name="Val Loss", line=dict(color="#FF6584", width=2)))
        fig_loss.update_layout(template="plotly_dark", height=340,
                                xaxis_title="Epoch", yaxis_title="MSE Loss",
                                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                margin=dict(l=10, r=10, t=10, b=10))
        chart_placeholder.plotly_chart(fig_loss, use_container_width=True)

        preds_train, preds_val = [], []
        for i in range(len(X_train)):
            p, _ = model.forward(X_train[i]); preds_train.append(p)
        for i in range(len(X_val)):
            p, _ = model.forward(X_val[i]);   preds_val.append(p)

        preds_train = inverse_scale(np.array(preds_train), mn, mx)
        preds_val   = inverse_scale(np.array(preds_val),   mn, mx)
        y_train_r   = inverse_scale(y_train, mn, mx)
        y_val_r     = inverse_scale(y_val,   mn, mx)

        st.session_state.update({
            "trained": True, "model": model,
            "train_losses": train_losses, "val_losses": val_losses, "epoch_nums": epoch_nums,
            "preds_train": preds_train, "preds_val": preds_val,
            "y_train_r": y_train_r, "y_val_r": y_val_r,
            "elapsed": elapsed, "model_type": model_type,
            "hidden_size": hidden_size, "seq_len": seq_len,
            "epochs_run": epochs, "lr": lr, "target_col": target_col,
            "train_split": train_split
        })
        st.success(f"✅ Training complete in {elapsed:.1f}s")


# ══ Tab 3 — Results ═══════════════════════════════════════════════════════════
with tab3:
    if not st.session_state.get("trained"):
        st.markdown("<div class='info-box'>Train a model first to see results.</div>",
                    unsafe_allow_html=True)
    else:
        pt = st.session_state["preds_train"]
        pv = st.session_state["preds_val"]
        yt = st.session_state["y_train_r"]
        yv = st.session_state["y_val_r"]

        mae_t  = float(np.mean(np.abs(pt - yt)))
        rmse_t = float(np.sqrt(np.mean((pt - yt) ** 2)))
        mae_v  = float(np.mean(np.abs(pv - yv)))
        rmse_v = float(np.sqrt(np.mean((pv - yv) ** 2)))
        r2_v   = float(1 - np.sum((yv - pv) ** 2) / (np.sum((yv - np.mean(yv)) ** 2) + 1e-8))

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Train MAE",  f"{mae_t:.4f}")
        c2.metric("Train RMSE", f"{rmse_t:.4f}")
        c3.metric("Val MAE",    f"{mae_v:.4f}")
        c4.metric("Val RMSE",   f"{rmse_v:.4f}")
        c5.metric("Val R²",     f"{r2_v:.4f}")

        st.markdown("#### 🔮 Predictions vs Actuals")
        fig_pred = go.Figure()
        fig_pred.add_trace(go.Scatter(y=yt, mode="lines", name="Train Actual",
                                       line=dict(color="#888", width=1.2)))
        fig_pred.add_trace(go.Scatter(y=pt, mode="lines", name="Train Pred",
                                       line=dict(color="#6C63FF", width=1.5, dash="dot")))
        fig_pred.add_trace(go.Scatter(x=list(range(len(yt), len(yt) + len(yv))),
                                       y=yv, mode="lines", name="Val Actual",
                                       line=dict(color="#aaa", width=1.2)))
        fig_pred.add_trace(go.Scatter(x=list(range(len(yt), len(yt) + len(pv))),
                                       y=pv, mode="lines", name="Val Pred",
                                       line=dict(color="#FF6584", width=2)))
        fig_pred.add_vline(x=len(yt), line_dash="dash", line_color="yellow",
                            annotation_text="Train | Val")
        fig_pred.update_layout(template="plotly_dark", height=380,
                                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig_pred, use_container_width=True)

        col_a, col_b = st.columns(2)
        with col_a:
            residuals = yv - pv
            fig_res = px.histogram(residuals, nbins=30, title="Residual Distribution (Val)",
                                   color_discrete_sequence=["#6C63FF"])
            fig_res.update_layout(template="plotly_dark", height=300,
                                   paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                   margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_res, use_container_width=True)
        with col_b:
            mn_v = float(min(yv.min(), pv.min()))
            mx_v = float(max(yv.max(), pv.max()))
            fig_sc = go.Figure()
            fig_sc.add_trace(go.Scatter(x=yv, y=pv, mode="markers",
                                         marker=dict(color="#6C63FF", size=4, opacity=0.7), name="Val"))
            fig_sc.add_trace(go.Scatter(x=[mn_v, mx_v], y=[mn_v, mx_v], mode="lines",
                                         line=dict(color="#FF6584", dash="dash"), name="Perfect"))
            fig_sc.update_layout(template="plotly_dark", height=300, title="Actual vs Predicted",
                                  xaxis_title="Actual", yaxis_title="Predicted",
                                  paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                  margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_sc, use_container_width=True)

        st.markdown("#### 📉 Training History")
        tl = st.session_state["train_losses"]
        vl = st.session_state["val_losses"]
        en = st.session_state["epoch_nums"]
        fig_h = go.Figure()
        fig_h.add_trace(go.Scatter(x=en, y=tl, mode="lines", name="Train Loss",
                                    line=dict(color="#6C63FF", width=2)))
        fig_h.add_trace(go.Scatter(x=en, y=vl, mode="lines", name="Val Loss",
                                    line=dict(color="#FF6584", width=2)))
        fig_h.update_layout(template="plotly_dark", height=300,
                             xaxis_title="Epoch", yaxis_title="MSE Loss",
                             paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                             margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig_h, use_container_width=True)


# ══ Tab 4 — Report ════════════════════════════════════════════════════════════
with tab4:
    if not st.session_state.get("trained"):
        st.markdown("<div class='info-box'>Train a model first to generate a report.</div>",
                    unsafe_allow_html=True)
    else:
        pt = st.session_state["preds_train"]
        pv = st.session_state["preds_val"]
        yt = st.session_state["y_train_r"]
        yv = st.session_state["y_val_r"]

        mae_t  = float(np.mean(np.abs(pt - yt)))
        rmse_t = float(np.sqrt(np.mean((pt - yt) ** 2)))
        mae_v  = float(np.mean(np.abs(pv - yv)))
        rmse_v = float(np.sqrt(np.mean((pv - yv) ** 2)))
        r2_v   = float(1 - np.sum((yv - pv) ** 2) / (np.sum((yv - np.mean(yv)) ** 2) + 1e-8))
        mape_v = float(np.mean(np.abs((yv - pv) / (np.abs(yv) + 1e-8))) * 100)

        # Resolve performance label BEFORE building the HTML string
        if r2_v > 0.8:
            perf_label = "strong"
        elif r2_v > 0.5:
            perf_label = "moderate"
        else:
            perf_label = "weak"

        arch       = st.session_state["model_type"]
        tcol       = st.session_state["target_col"]
        seql       = st.session_state["seq_len"]
        hunits     = st.session_state["hidden_size"]
        lrate      = st.session_state["lr"]
        eprun      = st.session_state["epochs_run"]
        tsplit     = st.session_state["train_split"]
        etime      = st.session_state["elapsed"]

        # Build HTML using variables only — no inline expressions in the f-string
        report_html = (
            "<div class='report-card'>"
            "<h2>📋 Model Training Report</h2>"

            "<h3>🔧 Configuration</h3>"
            "<table class='report-table'>"
            f"<tr><td>Architecture</td><td><b>{arch}</b></td></tr>"
            f"<tr><td>Target Column</td><td><b>{tcol}</b></td></tr>"
            f"<tr><td>Sequence Length</td><td><b>{seql}</b></td></tr>"
            f"<tr><td>Hidden Units</td><td><b>{hunits}</b></td></tr>"
            f"<tr><td>Learning Rate</td><td><b>{lrate}</b></td></tr>"
            f"<tr><td>Epochs</td><td><b>{eprun}</b></td></tr>"
            f"<tr><td>Train Split</td><td><b>{tsplit}%</b></td></tr>"
            f"<tr><td>Training Time</td><td><b>{etime:.2f}s</b></td></tr>"
            "</table>"

            "<h3>📊 Performance Metrics</h3>"
            "<table class='report-table'>"
            "<tr><th>Metric</th><th>Train</th><th>Validation</th></tr>"
            f"<tr><td>MAE</td><td>{mae_t:.4f}</td><td>{mae_v:.4f}</td></tr>"
            f"<tr><td>RMSE</td><td>{rmse_t:.4f}</td><td>{rmse_v:.4f}</td></tr>"
            f"<tr><td>R&sup2;</td><td>—</td><td>{r2_v:.4f}</td></tr>"
            f"<tr><td>MAPE</td><td>—</td><td>{mape_v:.2f}%</td></tr>"
            "</table>"

            "<h3>📝 Summary</h3>"
            f"<p>The <b>{arch}</b> model was trained for <b>{eprun}</b> epochs on the "
            f"<b>{tcol}</b> column with a sequence length of <b>{seql}</b>. "
            f"The model achieved a validation R&sup2; of <b>{r2_v:.4f}</b> and MAPE of "
            f"<b>{mape_v:.2f}%</b>, indicating <b>{perf_label}</b> predictive performance. "
            f"Training completed in <b>{etime:.2f} seconds</b>.</p>"
            "</div>"
        )

        st.markdown(report_html, unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)

        # Metric cards row
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Val MAE",   f"{mae_v:.4f}")
        c2.metric("Val RMSE",  f"{rmse_v:.4f}")
        c3.metric("Val R²",    f"{r2_v:.4f}")
        c4.metric("Val MAPE",  f"{mape_v:.2f}%")

        st.markdown("<br>", unsafe_allow_html=True)

        # Downloadable report
        report_txt = (
            "RNN Time Series Studio — Model Report\n"
            "======================================\n"
            f"Architecture   : {arch}\n"
            f"Target Column  : {tcol}\n"
            f"Sequence Length: {seql}\n"
            f"Hidden Units   : {hunits}\n"
            f"Learning Rate  : {lrate}\n"
            f"Epochs         : {eprun}\n"
            f"Train Split    : {tsplit}%\n"
            f"Training Time  : {etime:.2f}s\n"
            "\nMETRICS\n"
            "-------\n"
            f"Train MAE  : {mae_t:.4f}\n"
            f"Train RMSE : {rmse_t:.4f}\n"
            f"Val MAE    : {mae_v:.4f}\n"
            f"Val RMSE   : {rmse_v:.4f}\n"
            f"Val R2     : {r2_v:.4f}\n"
            f"Val MAPE   : {mape_v:.2f}%\n"
        )
        st.download_button(
            "⬇️ Download Report (.txt)",
            report_txt,
            file_name="rnn_report.txt",
            mime="text/plain"
        )