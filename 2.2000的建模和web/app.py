import pathlib, pickle, io, base64
from flask import Flask, render_template, request, jsonify
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.api as sm

# ---------- 1. 初始化 ----------
app = Flask(__name__)
MODEL_ROOT = pathlib.Path("model")

# 载入模型
MODELS = {
    "A":  pickle.load(open(MODEL_ROOT / "Group_A"  / "Group_A.pkl",  "rb")),
    "S":  pickle.load(open(MODEL_ROOT / "Group_S"  / "Group_S.pkl",  "rb")),
    "AS": pickle.load(open(MODEL_ROOT / "Group_AS" / "Group_AS.pkl", "rb")),
}

# 每个模型需要的特征列
FEATS = {
    "A":  ["SE", "Age", "LT", "PD"],
    "S":  ["SE", "AL", "SFCT", "PD"],
    "AS": ["SE", "AL", "SFCT", "LT"],
}

LABELS = {
    "A":  "0.01 % Atropine (Group A)",
    "S":  "LARI (Group S)",
    "AS": "Combination Therapy (Group AS)"
}

# ---------- 2. 公共工具 ----------
def predict_with_ci(model, X_df):
    """
    单行 DataFrame → 点估计 + 95%CI
    - X_df 已包含所需特征
    - 自动 add_constant() 以匹配训练时 design-matrix
    """
    X_exog = sm.add_constant(X_df, has_constant="add")
    try:
        pr = model.get_prediction(X_exog)
        mean = float(pr.predicted_mean[0])
        ci_low, ci_up = map(float, pr.conf_int(0.05)[0])
        return mean, ci_low, ci_up
    except AttributeError:
        mean = float(model.predict(X_exog)[0])
        return mean, None, None


def predict_json(form):
    """把前端 FormData → dict{label:{y,lo,hi}}"""
    out = {}
    for k in ["A", "S", "AS"]:
        feats = FEATS[k]
        X = pd.DataFrame({c: [float(form[c])] for c in feats})
        y, lo, hi = predict_with_ci(MODELS[k], X)
        out[LABELS[k]] = {"y": round(y, 3), "lo": lo, "hi": hi}
    return out

# ---------- 3. API 路由 ----------
@app.route("/api/predict", methods=["POST"])
def api_predict():
    return jsonify(predict_json(request.form))


@app.route("/api/plot", methods=["POST"])
def api_plot():
    preds = predict_json(request.form)

    labels, y, err_low, err_high = [], [], [], []
    for lab, info in preds.items():
        labels.append(lab)
        y.append(info["y"])
        if info["lo"] is not None:
            err_low.append(info["y"] - info["lo"])
            err_high.append(info["hi"] - info["y"])
        else:
            err_low.append(0); err_high.append(0)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.errorbar(labels, y, yerr=[err_low, err_high],
                fmt="o", capsize=5, linewidth=1.2)
    ax.set_ylabel("Predicted SE (D) After 1 Year")
    ax.set_title("95 % Confidence Interval")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    plt.close(fig)
    img64 = base64.b64encode(buf.getvalue()).decode()
    return jsonify({"img": f"data:image/png;base64,{img64}"})


# ---------- 4. 首页 ----------
@app.route("/")
def index():
    return render_template("index.html")


if __name__ == "__main__":
    # 生产环境请用 gunicorn / waitress
    app.run(host="0.0.0.0", port=5000, debug=True)
