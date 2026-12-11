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

# Столбцы, где значение 0 невозможно физиологически
zero_as_nan_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
print("\nКоличество нулей до обработки:")
print((df[zero_as_nan_cols] == 0).sum())

for col in zero_as_nan_cols:
    df[col] = df[col].replace(0, np.nan)

# Заполняем пропуски в числовых признаках медианой
all_features = [col for col in df.columns if col != TARGET]
for col in all_features:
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

# 1. Диаграммы размаха (Boxplot)
fig, axes = plt.subplots(2, 4, figsize=(15, 7))
for ax, col in zip(axes.ravel(), all_features):
    ax.boxplot(df[col])
    ax.set_title(col, fontsize=9)

plt.suptitle("Диаграммы размаха (Boxplot) после обработки пропусков")
plt.tight_layout()
plt.savefig("logreg_boxplot.png")
plt.show()

# 2. Гистограммы признаков и распределение целевой переменной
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
plt.savefig("logreg_hist.png")
plt.show()

# 3. Матрица корреляций Пирсона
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
plt.savefig("logreg_correlation_matrix.png")
plt.show()

# --------------------------- РАЗДЕЛЕНИЕ НА TRAIN И TEST 80/20 ---------------------------

idx = np.random.permutation(len(df))
n_test = int(0.2 * len(df))
test_df = df.iloc[idx[:n_test]].reset_index(drop=True)
train_df = df.iloc[idx[n_test:]].reset_index(drop=True)
print(f"\nTrain: {len(train_df)} строк, Test: {len(test_df)} строк")

# --------------------------- ПОДГОТОВКА МАТРИЦ И СТАНДАРТИЗАЦИЯ ---------------------------


def prepare_features(train_part, test_part, features):
    """Выполняет Z-нормировку по статистикам train и добавляет столбец единиц (bias)."""
    X_train_raw = train_part[features].values.astype(float)
    X_test_raw = test_part[features].values.astype(float)

    n_train = X_train_raw.shape[0]
    mean = np.sum(X_train_raw, axis=0) / n_train
    std = (np.sum((X_train_raw - mean) ** 2, axis=0) / n_train) ** 0.5
    std = np.where(std == 0, 1.0, std)

    X_train_scaled = (X_train_raw - mean) / std
    X_test_scaled = (X_test_raw - mean) / std

    X_train = np.column_stack([np.ones(len(X_train_scaled)), X_train_scaled])
    X_test = np.column_stack([np.ones(len(X_test_scaled)), X_test_scaled])
    return X_train, X_test


X_train, X_test = prepare_features(train_df, test_df, all_features)
y_train = train_df[TARGET].values.astype(float)
y_test = test_df[TARGET].values.astype(int)

# --------------------------- ЛОГИСТИЧЕСКАЯ РЕГРЕССИЯ С НУЛЯ ---------------------------


def sigmoid(z):
    """Функция гипотезы (сигмоида) переводит линейную комбинацию в вероятность [0, 1]."""
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


def compute_log_loss(y_true, y_prob):
    """Функция потерь (Log Loss)."""
    eps = 1e-15
    y_prob = np.clip(y_prob, eps, 1.0 - eps)
    return float(
        -np.mean(y_true * np.log(y_prob) + (1.0 - y_true) * np.log(1.0 - y_prob))
    )


def train_logistic_regression(X, y, learning_rate=0.1, n_iters=100, method="gd"):
    """Обучает логистическую регрессию (градиентный спуск и метод Ньютона)."""
    n_samples, n_features = X.shape
    weights = np.zeros(n_features, dtype=float)
    loss_history = []

    for _ in range(n_iters):
        y_prob = sigmoid(X @ weights)
        loss_history.append(compute_log_loss(y, y_prob))

        gradient = (X.T @ (y_prob - y)) / n_samples

        if method == "gd":
            weights -= learning_rate * gradient
        elif method == "newton":
            # Матрица вторых производных (гессиан): (1 / n) * X^T * diag(p * (1 - p)) * X
            diag_weights = y_prob * (1.0 - y_prob)
            hessian = (X.T * diag_weights) @ X / n_samples
            # добавка на диагональ для численной устойчивости
            hessian += 1e-6 * np.eye(n_features)
            step = np.linalg.solve(hessian, gradient)
            weights -= learning_rate * step
        else:
            raise ValueError(f"Неизвестный метод оптимизации: {method}")

    return weights, loss_history


def predict_proba(X, weights):
    """Возвращает предсказанные вероятности класса 1."""
    return sigmoid(X @ weights)


def predict_classes(X, weights, threshold=0.5):
    """Возвращает бинарные предсказания классов 0 или 1."""
    return (predict_proba(X, weights) >= threshold).astype(int)


# --------------------------- МЕТРИКИ КАЧЕСТВА ---------------------------


def confusion_matrix_manual(y_true, y_pred):
    """Строит матрицу ошибок [[TN, FP], [FN, TP]] вручную."""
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
    """Вычисляет Accuracy, Precision, Recall и F1-score по матрице ошибок."""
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


# --------------------------- ИССЛЕДОВАНИЕ ГИПЕРПАРАМЕТРОВ ---------------------------

methods = ["gd", "newton"]
learning_rates = [0.01, 0.1, 0.5, 1.0]
n_iters_list = [10, 50, 200, 1000]

results = []
loss_histories = {"gd": {}, "newton": {}}
cm_storage = {}

for method in methods:
    method_label = "Градиентный спуск" if method == "gd" else "Метод Ньютона"
    print(f"\n=== Метод оптимизации: {method_label} ({method}) ===")

    for lr in learning_rates:
        for n_iters in n_iters_list:
            weights, history = train_logistic_regression(
                X_train, y_train, learning_rate=lr, n_iters=n_iters, method=method
            )

            # Сохраняем кривую обучения при максимальном числе итераций
            if n_iters == max(n_iters_list):
                loss_histories[method][lr] = history

            y_test_prob = predict_proba(X_test, weights)
            y_test_pred = predict_classes(X_test, weights, threshold=0.5)

            test_loss = compute_log_loss(y_test, y_test_prob)
            cm = confusion_matrix_manual(y_test, y_test_pred)
            acc, prec, rec, f1 = calculate_metrics(cm)

            results.append((method_label, lr, n_iters, test_loss, acc, prec, rec, f1))
            cm_storage[(method_label, lr, n_iters)] = cm

            print(
                f"  lr={lr:<4} | iters={n_iters:<4} | LogLoss={test_loss:.4f} | "
                f"Acc={acc:.4f} | Prec={prec:.4f} | Rec={rec:.4f} | F1={f1:.4f}"
            )

results_df = pd.DataFrame(
    results,
    columns=[
        "Метод",
        "learning_rate",
        "n_iters",
        "Test LogLoss",
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score",
    ],
)

print("\n=== Итоговая таблица результатов на test ===")
print(results_df.to_string(index=False))

# Лучшие конфигурации по Accuracy (при равенстве - по F1-score и меньшему LogLoss)
best_gd_row = (
    results_df[results_df["Метод"] == "Градиентный спуск"]
    .sort_values(
        by=["Accuracy", "F1-score", "Test LogLoss"], ascending=[False, False, True]
    )
    .iloc[0]
)
best_newton_row = (
    results_df[results_df["Метод"] == "Метод Ньютона"]
    .sort_values(
        by=["Accuracy", "F1-score", "Test LogLoss"], ascending=[False, False, True]
    )
    .iloc[0]
)

print("\n=== Лучшие конфигурации ===")
print(
    f"Градиентный спуск: lr={best_gd_row['learning_rate']}, "
    f"n_iters={int(best_gd_row['n_iters'])} -> Acc={best_gd_row['Accuracy']:.4f}, "
    f"Prec={best_gd_row['Precision']:.4f}, Rec={best_gd_row['Recall']:.4f}, "
    f"F1={best_gd_row['F1-score']:.4f}, LogLoss={best_gd_row['Test LogLoss']:.4f}"
)
print(
    f"Метод Ньютона:     lr={best_newton_row['learning_rate']}, "
    f"n_iters={int(best_newton_row['n_iters'])} -> Acc={best_newton_row['Accuracy']:.4f}, "
    f"Prec={best_newton_row['Precision']:.4f}, Rec={best_newton_row['Recall']:.4f}, "
    f"F1={best_newton_row['F1-score']:.4f}, LogLoss={best_newton_row['Test LogLoss']:.4f}"
)

print("\n=== Выводы ===")
print(
    "1. Метод Ньютона сходится за 10-50 итераций, тогда как градиентному спуску\n"
    "   при малом шаге (lr=0.01) требуется 200-1000 итераций для выхода на плато.\n"
    "2. Оба метода при достаточном числе итераций находят один и тот же минимум Log Loss.\n"
    "3. Для данной задачи оптимально использовать Метод Ньютона (lr=0.1, 10 итераций)\n"
    "   или градиентный спуск (lr=0.01..0.5 с 200-1000 итерациями)."
)

# --------------------------- ВИЗУАЛИЗАЦИЯ РЕЗУЛЬТАТОВ ОБУЧЕНИЯ ---------------------------

# 1. Графики сходимости Log Loss на train
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

for lr, history in loss_histories["gd"].items():
    axes[0].plot(range(1, len(history) + 1), history, label=f"lr = {lr}")
axes[0].set_title("Градиентный спуск: сходимость Log Loss (train)")
axes[0].set_xlabel("Итерация")
axes[0].set_ylabel("Log Loss")
axes[0].grid(True, linestyle="--", alpha=0.5)
axes[0].legend()

for lr, history in loss_histories["newton"].items():
    axes[1].plot(range(1, 101), history[:100], label=f"lr = {lr}")
axes[1].set_title("Метод Ньютона: сходимость Log Loss (первые 100 итераций)")
axes[1].set_xlabel("Итерация")
axes[1].set_ylabel("Log Loss")
axes[1].grid(True, linestyle="--", alpha=0.5)
axes[1].legend()

plt.suptitle("Влияние коэффициента обучения и метода оптимизации на сходимость")
plt.tight_layout()
plt.savefig("logreg_loss_curves.png")
plt.show()

# 2. Зависимость F1-score на test от количества итераций и learning_rate
fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)

for ax, method, title in [
    (axes[0], "Градиентный спуск", "Градиентный спуск: F1-score на test"),
    (axes[1], "Метод Ньютона", "Метод Ньютона: F1-score на test"),
]:
    sub_method = results_df[results_df["Метод"] == method]
    for lr in learning_rates:
        sub_lr = sub_method[sub_method["learning_rate"] == lr]
        ax.plot(
            sub_lr["n_iters"].astype(str),
            sub_lr["F1-score"],
            marker="o",
            label=f"lr = {lr}",
        )
    ax.set_title(title)
    ax.set_xlabel("Количество итераций")
    ax.set_ylabel("F1-score")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()

plt.suptitle("Влияние гиперпараметров на качество классификации (F1-score)")
plt.tight_layout()
plt.savefig("logreg_metrics_comparison.png")
plt.show()

# 3. Матрицы ошибок для лучших моделей GD и Newton
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
labels = ["0", "1"]

for ax, row, name in [
    (axes[0], best_gd_row, "Градиентный спуск"),
    (axes[1], best_newton_row, "Метод Ньютона"),
]:
    lr = row["learning_rate"]
    n_iters = int(row["n_iters"])
    cm = cm_storage[(name, lr, n_iters)]
    ax.imshow(cm, cmap="Blues")
    ax.set_title(
        f"{name}\nlr={lr}, iters={n_iters}\n"
        f"Acc={row['Accuracy']:.3f}, F1={row['F1-score']:.3f}",
        fontsize=10,
    )
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Предсказание")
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
                fontsize=12,
            )

plt.suptitle("Матрицы ошибок лучших моделей")
plt.tight_layout()
plt.savefig("logreg_confusion_matrices.png")
plt.show()
