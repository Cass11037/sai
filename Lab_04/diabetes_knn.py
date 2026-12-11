import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

np.random.seed(67)

df = pd.read_csv("diabetes.csv")
# 0 - нет диабета, 1 - есть диабет
TARGET = "Outcome"

print("--------- Первые 5 строк таблицы ---------")
print(df.head())
print("--------- Информация о таблице ---------")
print(df.info())
print("--------- Явные пропущенные значения до очистки ---------")
print(df.isna().sum())

# --------------------------- ПРЕДОБРАБОТКА ДАННЫХ ---------------------------

# Берем столбцы, где 0 просто невозможен логически
zero_as_nan_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
print("\nКоличество нулей до обработки:")
print((df[zero_as_nan_cols] == 0).sum())

# Заменяем на NaN
for col in zero_as_nan_cols:
    df[col] = df[col].replace(0, np.nan)

# Обработка категориальных признаков
cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
encoded_cat_count = 0
for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])
    unique_vals = sorted(df[col].unique())
    mapping = {val: idx for idx, val in enumerate(unique_vals)}
    df[col] = df[col].map(mapping)
    encoded_cat_count += 1
print(f"\nКатегориальных признаков закодировано: {encoded_cat_count}")

# Заполнение пропущенных значений в числовых столбцах медианой
num_cols = [col for col in df.columns if col != TARGET and col not in cat_cols]
for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

df[TARGET] = df[TARGET].astype(int)

print("\nПропущенные значения после предобработки:")
print(df.isna().sum())

# --------------------------- СТАТИСТИКА И ВИЗУАЛИЗАЦИЯ ---------------------------

print("\n-------- Статистика по очищенным данным ---------")
print(df.describe())

quantiles = [0.05, 0.25, 0.5, 0.75, 0.95]
print("\n-------- Квантили по очищенным данным ---------")
print(df.quantile(quantiles))

all_features = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "Pedigree",
    "Age",
]


fig, axes = plt.subplots(2, 4, figsize=(15, 7))
for ax, col in zip(axes.ravel(), all_features):
    ax.boxplot(df[col])
    ax.set_title(col, fontsize=9)

plt.suptitle("Диаграммы размаха (Boxplot) после обработки пропусков")
plt.tight_layout()
plt.savefig("knn_boxplot.png")
plt.show()

fig, axes = plt.subplots(3, 3, figsize=(14, 10))
for ax, col in zip(axes.ravel(), all_features):
    ax.hist(df[col], bins=20, edgecolor="black", alpha=0.75)
    ax.axvline(
        df[col].mean(), color="red", linestyle="-", linewidth=1.5, label="Среднее"
    )
    ax.axvline(
        df[col].median(), color="black", linestyle="--", linewidth=1.5, label="Медиана"
    )
    ax.set_title(col)

axes[0, 0].legend(fontsize=8)
df[TARGET].value_counts().sort_index().plot(
    kind="bar", ax=axes[2, 2], edgecolor="black"
)
axes[2, 2].set_title(f"{TARGET} (0 - здоров, 1 - диабет)")
axes[2, 2].tick_params(axis="x", rotation=0)

plt.suptitle("Гистограммы: распределение признаков и целевой переменной")
plt.tight_layout()
plt.savefig("knn_hist.png")
plt.show()

corr = df.corr()
print("\nКорреляция с целевой переменной:\n", corr[TARGET].sort_values(ascending=False))

plt.figure(figsize=(8, 6))
plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
plt.colorbar()
plt.xticks(range(len(corr)), corr.columns, rotation=90)
plt.yticks(range(len(corr)), corr.columns)
for i in range(len(corr)):
    for j in range(len(corr)):
        plt.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
plt.title("Матрица корреляций Пирсона")
plt.tight_layout()
plt.savefig("knn_correlation_matrix.png")
plt.show()

# --------------------------- 3D-ВИЗУАЛИЗАЦИЯ ПРИЗНАКОВ ---------------------------

# 3 признака с наибольшей корреляцией с целевой
top3_features = (
    corr[TARGET].drop(TARGET).abs().sort_values(ascending=False).index[:3].tolist()
)
f1, f2, f3 = top3_features

fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection="3d")

mask_0 = df[TARGET] == 0
mask_1 = df[TARGET] == 1

ax.scatter(
    df.loc[mask_0, f1],
    df.loc[mask_0, f2],
    df.loc[mask_0, f3],
    c="tab:blue",
    label="Outcome = 0 (нет диабета)",
    alpha=0.5,
    s=20,
)
ax.scatter(
    df.loc[mask_1, f1],
    df.loc[mask_1, f2],
    df.loc[mask_1, f3],
    c="tab:red",
    label="Outcome = 1 (диабет)",
    alpha=0.6,
    s=20,
)

ax.set_xlabel(f1)
ax.set_ylabel(f2)
ax.set_zlabel(f3)
ax.set_title(f"3D-визуализация признаков: {f1}, {f2}, {f3}")
ax.legend()
plt.tight_layout()
plt.savefig("knn_3d_scatter.png")
plt.show()

# --------------------------- РАЗДЕЛЕНИЕ НА TRAIN И TEST 80/20 ---------------------------

idx = np.random.permutation(len(df))
n_test = int(0.2 * len(df))
test_df = df.iloc[idx[:n_test]].reset_index(drop=True)
train_df = df.iloc[idx[n_test:]].reset_index(drop=True)
print(f"\nTrain: {len(train_df)} строк, Test: {len(test_df)} строк")

# --------------------------- ФУНКЦИИ ---------------------------


def build_matrices(features):
    """Берёт выбранные признаки и масштабирует их (Z-нормировка)
    по статистикам TRAIN."""
    X_train = train_df[features].values.astype(float)
    X_test = test_df[features].values.astype(float)

    n_train = X_train.shape[0]
    mean = np.sum(X_train, axis=0) / n_train
    # ((х - х_ср)**2 / n) **1/2
    std = (np.sum((X_train - mean) ** 2, axis=0) / n_train) ** 0.5
    std = np.where(std == 0, 1.0, std)

    X_train_scaled = (X_train - mean) / std
    X_test_scaled = (X_test - mean) / std
    return X_train_scaled, X_test_scaled


def compute_distance_matrix(X_test, X_train):
    """Вычисляет матрицу евклидовых расстояний между объектами X_test и X_train"""
    n_test_rows = X_test.shape[0]
    n_train_rows = X_train.shape[0]
    # строка = расстояние нового пациента до каждого старого
    dist_matrix = np.zeros((n_test_rows, n_train_rows), dtype=float)

    for i in range(n_test_rows):
        diff = X_train - X_test[i]
        # евклидово расстояние: ((х_1 - у_1)**2 + ... + (х_n + y_n)**2)**1/2
        sq_dist = np.sum(diff**2, axis=1)
        dist_matrix[i] = sq_dist**0.5

    return dist_matrix


def predict_knn(X_train, y_train, X_test, k):
    """Предсказывает классы для X_test методом k-ближайших соседей."""
    dist_matrix = compute_distance_matrix(X_test, X_train)
    n_test_rows = X_test.shape[0]
    y_pred = np.zeros(n_test_rows, dtype=int)

    # для каждого тестового пациента ищем k ближайших соседей и голосуем
    for i in range(n_test_rows):
        # расстояния от i-го пациента до всех пациентов из train
        dists = dist_matrix[i]
        nn_indices = np.argsort(dists)[:k]
        nn_labels = y_train[nn_indices]

        votes_0 = 0
        votes_1 = 0
        for label in nn_labels:
            if label == 1:
                votes_1 += 1
            else:
                votes_0 += 1

        if votes_1 > votes_0:
            y_pred[i] = 1
        elif votes_0 > votes_1:
            y_pred[i] = 0
        else:
            # При равенстве голосов берём класс ближайшего соседа
            y_pred[i] = nn_labels[0]

    return y_pred


def confusion_matrix_manual(y_true, y_pred):
    """Строит матрицу ошибок 2x2:
    [[TN, FP],
     [FN, TP]]"""
    tn = fp = fn = tp = 0
    for yt, yp in zip(y_true, y_pred):
        if yt == 0 and yp == 0:
            tn += 1
        elif yt == 0 and yp == 1:
            fp += 1
        elif yt == 1 and yp == 0:
            fn += 1
        elif yt == 1 and yp == 1:
            tp += 1
    return np.array([[tn, fp], [fn, tp]], dtype=int)


def calculate_metrics(cm):
    """Вычисляет Accuracy, Precision (точность P), Recall (полнота) и F1-score (гармоническое среднее) по матрице ошибок."""
    tn, fp = cm[0, 0], cm[0, 1]
    fn, tp = cm[1, 0], cm[1, 1]

    total = tn + fp + fn + tp
    accuracy = (tp + tn) / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        (2 * precision * recall / (precision + recall))
        if (precision + recall) > 0
        else 0.0
    )

    return accuracy, precision, recall, f1


# --------------------------- ОБУЧЕНИЕ И ОЦЕНКА МОДЕЛЕЙ k-NN ---------------------------

y_train = train_df[TARGET].values.astype(int)
y_test = test_df[TARGET].values.astype(int)

# Модель 1: случайный отбор 4 признаков
random_features = np.random.choice(all_features, size=4, replace=False).tolist()

# Модель 2: фиксированный набор признаков
fixed_features = ["Glucose", "BMI", "Age", "Insulin"]

models = {
    "model_1 (случайные признаки)": random_features,
    "model_2 (фиксированные признаки)": fixed_features,
}

k_values = [1, 3, 5, 7, 10, 15]
results = []
cm_storage = {}

for name, features in models.items():
    print(f"\n=== {name} ===")
    print(f"Признаки: {features}")
    X_train, X_test = build_matrices(features)
    cm_storage[name] = {}

    for k in k_values:
        y_pred = predict_knn(X_train, y_train, X_test, k=k)
        cm = confusion_matrix_manual(y_test, y_pred)
        acc, prec, rec, f1 = calculate_metrics(cm)

        results.append((name, k, acc, prec, rec, f1))
        cm_storage[name][k] = (acc, cm)

        print(
            f"  k = {k:2d} | Accuracy = {acc:.4f} | Precision = {prec:.4f} "
            f"| Recall = {rec:.4f} | F1 = {f1:.4f}"
        )
        print(f"  Матрица ошибок ([[TN, FP], [FN, TP]]):\n{cm}")

# --------------------------- СРАВНЕНИЕ МОДЕЛЕЙ И ВИЗУАЛИЗАЦИЯ ОШИБОК ---------------------------

results_df = pd.DataFrame(
    results, columns=["Модель", "k", "Accuracy", "Precision", "Recall", "F1-score"]
)
print("\n=== Итоговая таблица метрик на test ===")
print(results_df.to_string(index=False))

# График зависимости Accuracy от k для обеих моделей
plt.figure(figsize=(8, 5))
for name in models.keys():
    sub = results_df[results_df["Модель"] == name]
    plt.plot(sub["k"], sub["Accuracy"], marker="o", label=name)

plt.xticks(k_values)
plt.xlabel("Количество соседей (k)")
plt.ylabel("Accuracy на test")
plt.title("Зависимость точности k-NN от числа соседей k")
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend()
plt.tight_layout()
plt.savefig("knn_accuracy_vs_k.png")
plt.show()

# Визуализация матриц ошибок для ВСЕХ моделей и ВСЕХ значений k
model_names = list(models.keys())
fig, axes = plt.subplots(len(model_names), len(k_values), figsize=(18, 6))
labels = ["0", "1"]

for r, name in enumerate(model_names):
    for c, k in enumerate(k_values):
        ax = axes[r, c]
        acc, cm = cm_storage[name][k]
        ax.imshow(cm, cmap="Blues")
        ax.set_title(f"{name.split()[0]}, k={k}\nAcc={acc:.3f}", fontsize=9)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(labels)
        ax.set_yticklabels(labels)
        if r == len(model_names) - 1:
            ax.set_xlabel("Предсказание")
        if c == 0:
            ax.set_ylabel("Факт")

        for i in range(2):
            for j in range(2):
                color = "white" if cm[i, j] > cm.max() / 2 else "black"
                ax.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=10,
                )

plt.suptitle("Матрицы ошибок для всех моделей и значений k")
plt.tight_layout()
plt.savefig("knn_confusion_matrices.png")
plt.show()
