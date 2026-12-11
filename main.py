
import os
import time
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    roc_curve,
    classification_report
)

from xgboost import XGBClassifier
import shap
from lime.lime_tabular import LimeTabularExplainer

warnings.filterwarnings("ignore")


TRAIN_PATH = "UNSW_NB15_training-set.csv"
TEST_PATH = "UNSW_NB15_testing-set.csv"

OUTPUT_DIR = "outputs"

THRESHOLD = 0.5
SHAP_SAMPLE_SIZE = 300
LIME_BG_SIZE = 2000

RANDOM_STATE = 42

os.makedirs(OUTPUT_DIR, exist_ok=True)


print("\n[1] ĐANG ĐỌC DỮ LIỆU")

if not os.path.exists(TRAIN_PATH):
    raise FileNotFoundError(
        f"Không tìm thấy file {TRAIN_PATH}"
    )

df_train = pd.read_csv(TRAIN_PATH)

if "label" not in df_train.columns:
    raise ValueError("Không tìm thấy cột label trong dữ liệu.")

use_official_test = os.path.exists(TEST_PATH)

if use_official_test:
    df_test = pd.read_csv(TEST_PATH)

    if "label" not in df_test.columns:
        raise ValueError("File test không có cột label.")

    print("Sử dụng tập Training và Testing chính thức.")

else:
    print("Không tìm thấy Testing-set.")
    print("Tự chia Training-set theo tỷ lệ 80/20.")

    df_train, df_test = train_test_split(
        df_train,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=df_train["label"]
    )


def clean_data(df):
    df = df.copy()

    drop_cols = ["id", "attack_cat"]

    df.drop(
        columns=[c for c in drop_cols if c in df.columns],
        inplace=True
    )

    df.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True
    )

    df.dropna(inplace=True)

    df.reset_index(drop=True, inplace=True)

    return df


def add_flow_features(df):
    df = df.copy()

    # Tạo đặc trưng mới từ lưu lượng mạng

    if {"sbytes", "spkts"}.issubset(df.columns):
        df["s_bytes_per_pkt"] = (
            df["sbytes"] / (df["spkts"] + 1)
        )

    if {"dbytes", "dpkts"}.issubset(df.columns):
        df["d_bytes_per_pkt"] = (
            df["dbytes"] / (df["dpkts"] + 1)
        )

    if {"sbytes", "dbytes"}.issubset(df.columns):
        df["total_bytes"] = (
            df["sbytes"] + df["dbytes"]
        )

        df["bytes_ratio"] = (
            (df["sbytes"] + 1) /
            (df["dbytes"] + 1)
        )

    if {"spkts", "dpkts"}.issubset(df.columns):
        df["total_pkts"] = (
            df["spkts"] + df["dpkts"]
        )

        df["pkts_ratio"] = (
            (df["spkts"] + 1) /
            (df["dpkts"] + 1)
        )

    return df


df_train = add_flow_features(clean_data(df_train))
df_test = add_flow_features(clean_data(df_test))


y_train = df_train["label"].astype(int)
y_test = df_test["label"].astype(int)

X_train_raw = df_train.drop(columns=["label"])
X_test_raw = df_test.drop(columns=["label"])

X_test_raw = X_test_raw.reindex(
    columns=X_train_raw.columns
)

feature_names = X_train_raw.columns.tolist()

cat_cols = X_train_raw.select_dtypes(
    include=["object", "category"]
).columns.tolist()

print("\n[2] TIỀN XỬ LÝ DỮ LIỆU")

encoder = OrdinalEncoder(
    handle_unknown="use_encoded_value",
    unknown_value=-1
)

if cat_cols:
    X_train_raw[cat_cols] = encoder.fit_transform(
        X_train_raw[cat_cols].astype(str)
    )

    X_test_raw[cat_cols] = encoder.transform(
        X_test_raw[cat_cols].astype(str)
    )

X_train = (
    X_train_raw
    .apply(pd.to_numeric, errors="coerce")
    .replace([np.inf, -np.inf], np.nan)
    .fillna(0)
)

X_test = (
    X_test_raw
    .apply(pd.to_numeric, errors="coerce")
    .replace([np.inf, -np.inf], np.nan)
    .fillna(0)
)

feature_names = X_train.columns.tolist()

print("Train:", X_train.shape)
print("Test :", X_test.shape)

print("\nPhân bố nhãn Training:")
print(y_train.value_counts())

print("\nPhân bố nhãn Testing:")
print(y_test.value_counts())


print("\n[3] HUẤN LUYỆN RANDOM FOREST")

rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    min_samples_split=2,
    class_weight="balanced_subsample",
    random_state=RANDOM_STATE,
    n_jobs=-1
)

start = time.time()

rf_model.fit(X_train, y_train)

rf_train_time = time.time() - start

start = time.time()

rf_proba = rf_model.predict_proba(X_test)[:, 1]

rf_predict_time = time.time() - start

rf_pred = (rf_proba >= THRESHOLD).astype(int)

print("Hoàn thành Random Forest.")

print("\n[4] HUẤN LUYỆN XGBOOST")

negative_count = int((y_train == 0).sum())
positive_count = int((y_train == 1).sum())

scale_weight = (
    negative_count / positive_count
    if positive_count > 0 else 1
)

xgb_model = XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_weight,
    eval_metric="logloss",
    random_state=RANDOM_STATE,
    n_jobs=-1
)

start = time.time()

xgb_model.fit(X_train, y_train)

xgb_train_time = time.time() - start

start = time.time()

xgb_proba = xgb_model.predict_proba(X_test)[:, 1]

xgb_predict_time = time.time() - start

xgb_pred = (xgb_proba >= THRESHOLD).astype(int)

print("Hoàn thành XGBoost.")


print("\n[5] ĐÁNH GIÁ HIỆU NĂNG")

def evaluate_model(name, y_true, y_pred, y_proba,
                   train_time, predict_time):

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    fpr = (
        fp / (fp + tn)
        if (fp + tn) > 0 else 0
    )

    result = {
        "Model": name,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "Recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "F1-score": f1_score(
            y_true, y_pred, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_true, y_proba),
        "PR-AUC": average_precision_score(
            y_true, y_proba
        ),
        "FPR": fpr,
        "Train_Time": train_time,
        "Predict_Time": predict_time,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    }

    print(f"\n===== {name} =====")

    for key, value in result.items():
        if isinstance(value, (float, np.floating)):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_true,
            y_pred,
            target_names=["Normal", "Attack"],
            zero_division=0
        )
    )

    return result, cm


rf_result, rf_cm = evaluate_model(
    "Random Forest",
    y_test,
    rf_pred,
    rf_proba,
    rf_train_time,
    rf_predict_time
)

xgb_result, xgb_cm = evaluate_model(
    "XGBoost",
    y_test,
    xgb_pred,
    xgb_proba,
    xgb_train_time,
    xgb_predict_time
)

results = pd.DataFrame([
    rf_result,
    xgb_result
])

results.to_csv(
    f"{OUTPUT_DIR}/model_comparison.csv",
    index=False
)


print("\n[6] TẠO CONFUSION MATRIX")

def save_confusion_matrix(cm, name, filename):

    plt.figure(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Normal", "Attack"],
        yticklabels=["Normal", "Attack"]
    )

    plt.title(name)
    plt.xlabel("Dự đoán")
    plt.ylabel("Thực tế")

    plt.tight_layout()

    plt.savefig(
        f"{OUTPUT_DIR}/{filename}",
        dpi=150
    )

    plt.close()


save_confusion_matrix(
    rf_cm,
    "Random Forest Confusion Matrix",
    "rf_confusion_matrix.png"
)

save_confusion_matrix(
    xgb_cm,
    "XGBoost Confusion Matrix",
    "xgb_confusion_matrix.png"
)

print("\n[7] TẠO ROC CURVE")

plt.figure(figsize=(7, 5))

for name, probability in [
    ("Random Forest", rf_proba),
    ("XGBoost", xgb_proba)
]:

    fpr_curve, tpr_curve, _ = roc_curve(
        y_test,
        probability
    )

    auc_value = roc_auc_score(
        y_test,
        probability
    )

    plt.plot(
        fpr_curve,
        tpr_curve,
        label=f"{name} (AUC={auc_value:.4f})"
    )

plt.plot(
    [0, 1],
    [0, 1],
    "--",
    label="Random classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/roc_curve.png",
    dpi=150
)

plt.close()


print("\n[8] TẠO FEATURE IMPORTANCE")

importance = pd.DataFrame({
    "Feature": feature_names,
    "Random Forest": rf_model.feature_importances_,
    "XGBoost": xgb_model.feature_importances_
})

importance.to_csv(
    f"{OUTPUT_DIR}/feature_importance.csv",
    index=False
)

importance_plot = importance.sort_values(
    "Random Forest",
    ascending=False
).head(15)

plt.figure(figsize=(9, 6))

sns.barplot(
    data=importance_plot,
    x="Random Forest",
    y="Feature"
)

plt.title("Top 15 Important Features - Random Forest")
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/feature_importance.png",
    dpi=150
)

plt.close()


print("\n[9] GIẢI THÍCH BẰNG SHAP")

explainer = shap.TreeExplainer(rf_model)

n_sample = min(
    SHAP_SAMPLE_SIZE,
    len(X_test)
)

X_sample = X_test.sample(
    n=n_sample,
    random_state=RANDOM_STATE
)

shap_values = explainer.shap_values(X_sample)


def get_positive_shap(values, class_idx=1):

    if isinstance(values, list):
        return np.asarray(values[class_idx])

    values = np.asarray(values)

    if values.ndim == 3:

        if values.shape[-1] == 2:
            return values[:, :, class_idx]

        if values.shape[1] == 2:
            return values[:, class_idx, :]

    return values


shap_attack = get_positive_shap(shap_values)


plt.figure()

shap.summary_plot(
    shap_attack,
    X_sample,
    feature_names=feature_names,
    show=False
)

plt.title("SHAP Summary - Attack")

plt.savefig(
    f"{OUTPUT_DIR}/shap_summary.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close()


attack_indices = np.where(y_test.to_numpy() == 1)[0]

if len(attack_indices) > 0:

    sample_idx = int(attack_indices[0])

else:

    sample_idx = 0

x_single = X_test.iloc[[sample_idx]]

single_shap = explainer.shap_values(x_single)

single_values = get_positive_shap(
    single_shap
)[0]

expected = np.asarray(
    explainer.expected_value
)

if expected.ndim == 0:
    base_value = float(expected)

elif expected.size > 1:
    base_value = float(expected.flatten()[1])

else:
    base_value = float(expected.flatten()[0])

explanation = shap.Explanation(
    values=single_values,
    base_values=base_value,
    data=x_single.iloc[0].to_numpy(),
    feature_names=feature_names
)

plt.figure()

shap.waterfall_plot(
    explanation,
    max_display=10,
    show=False
)

plt.title("SHAP Waterfall - Attack Sample")

plt.savefig(
    f"{OUTPUT_DIR}/shap_waterfall.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close()

print("\n[10] GIẢI THÍCH BẰNG LIME")

bg_size = min(
    LIME_BG_SIZE,
    len(X_train)
)

background = X_train.sample(
    n=bg_size,
    random_state=RANDOM_STATE
).to_numpy()

categorical_indices = []
categorical_names = {}

for i, col in enumerate(feature_names):

    if col in cat_cols:

        categorical_indices.append(i)

        encoder_index = cat_cols.index(col)

        categorical_names[i] = [
            str(v)
            for v in encoder.categories_[encoder_index]
        ]


lime_explainer = LimeTabularExplainer(
    training_data=background,
    feature_names=feature_names,
    class_names=["Normal", "Attack"],
    categorical_features=categorical_indices,
    categorical_names=categorical_names,
    mode="classification",
    random_state=RANDOM_STATE
)


def lime_predict(data):

    data = pd.DataFrame(
        data,
        columns=feature_names
    )

    return rf_model.predict_proba(data)


lime_exp = lime_explainer.explain_instance(
    data_row=x_single.iloc[0].to_numpy(),
    predict_fn=lime_predict,
    labels=(1,),
    num_features=10
)

fig = lime_exp.as_pyplot_figure(label=1)

plt.title("LIME Explanation - Attack Sample")

plt.tight_layout()

fig.savefig(
    f"{OUTPUT_DIR}/lime_explanation.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close(fig)



print("\n[11] LƯU MÔ HÌNH")

joblib.dump(
    rf_model,
    f"{OUTPUT_DIR}/random_forest.pkl"
)

joblib.dump(
    xgb_model,
    f"{OUTPUT_DIR}/xgboost.pkl"
)

joblib.dump(
    encoder,
    f"{OUTPUT_DIR}/encoder.pkl"
)

print("Đã lưu các mô hình.")

print("HOÀN THÀNH CHƯƠNG TRÌNH IDS + XAI")


print("\nKết quả so sánh mô hình:")
print(
    results[
        ["Model", "Accuracy", "Precision",
         "Recall", "F1-score", "ROC-AUC"]
    ].to_string(index=False)
)

print("\nCác kết quả được lưu tại:")
print(os.path.abspath(OUTPUT_DIR))

print("\nDanh sách file kết quả:")

for filename in sorted(os.listdir(OUTPUT_DIR)):
    print("-", filename)
