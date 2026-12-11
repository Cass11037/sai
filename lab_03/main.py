import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Устанавливаем фиксированное значение генератора случайных чисел
np.random.seed(67)

df = pd.read_csv("Student_Performance.csv")
# То, что собираемся предсказать
TARGET = "Performance Index"

print("--------- Первые 5 строк таблицы ---------")
print(df.head())
print("--------- Информация о таблице ---------")
print(df.info())
print("--------- Пропущенные значения ---------")
print(df.isna().sum())
print("-------- Статистика по числовым столбцам ---------")
print(df.describe())

# --------------------------- ВИЗУАЛИЗАЦИЯ ---------------------------
num_cols = [
    "Hours Studied",
    "Previous Scores",
    "Sleep Hours",
    "Sample Question Papers Practiced",
    TARGET,
]

# Построение диаграмм размаха для числовых столбцов
fig, axes = plt.subplots(1, len(num_cols), figsize=(15, 4))
for ax, col in zip(axes, num_cols):
    ax.boxplot(df[col])
    ax.set_title(col, fontsize=8)

plt.suptitle("Диаграммы размаха (Boxplot): визуализация квартилей и разброса")
plt.tight_layout()
plt.savefig("boxplot.png")
plt.show()

# Построение гистограмм
fig, axes = plt.subplots(2, 3, figsize=(14, 7))
for ax, col in zip(axes.ravel(), num_cols):
    ax.hist(df[col], bins=20, edgecolor="black")
    ax.set_title(col)
df["Extracurricular Activities"].value_counts().plot(kind="bar", ax=axes[1, 2])
axes[1, 2].set_title("Extracurricular Activities")
plt.suptitle("Гистограммы: распределение значений числовых столбцов")
plt.tight_layout()
plt.savefig("hist.png")
plt.show()

#  --------------------------- ПРЕДОБРАБОТКА ДАННЫХ И СИНТЕТИЧЕСКИЙ ПРИЗНАК ---------------------------

# Заполнение пропущенных значений в числовых столбцах медианой и в категориальном столбце модой
cat_col = "Extracurricular Activities"

for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

df[cat_col] = df[cat_col].fillna(df[cat_col].mode()[0])

# Кодирование категориального признака "Extracurricular Activities" в числовой формат (Yes -> 1, No -> 0)
df[cat_col] = df[cat_col].map({"Yes": 1, "No": 0})

# Синтетический признак: произведение часов учебы и предыдущих оценок
df["Hours x Previous"] = df["Hours Studied"] * df["Previous Scores"]
print("\n--- Первые 3 строки после кодирования и добавления признака ---")
print(df.head(3))


# Визуализация корреляционной матрицы с помощью тепловой карты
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
plt.savefig("correlation_matrix.png")
plt.show()


#  --------------------------- РАЗДЕЛЕНИЕ НА  TRAIN И TEST 80/20 ---------------------------

# Перемешиваем
idx = np.random.permutation(len(df))
n_test = int(0.2 * len(df))
test_df = df.iloc[idx[:n_test]]
train_df = df.iloc[idx[n_test:]]
print(f"\nTrain: {len(train_df)} строк, Test: {len(test_df)} строк")

#   --------------------------- ФУНКЦИИ ---------------------------


def build_matrices(features):
    """Берёт выбранные признаки, стандартизирует их по статистикам TRAIN
    и добавляет столбец единиц - свободный член."""
    X_train = train_df[features].values.astype(float)
    X_test = test_df[features].values.astype(float)

    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    X_train = (X_train - mean) / std  # нормировка (x - mean) / std
    X_test = (X_test - mean) / std  # к test применяем параметры train

    X_train = np.column_stack(
        [np.ones(len(X_train)), X_train]
    )  # добавляем столбец единиц (свободный член)
    X_test = np.column_stack([np.ones(len(X_test)), X_test])
    return X_train, X_test


def fit_ols(X, y):
    """Находит оптимальные коэффициенты w по формуле МНК:
    (X^T * X) * w = X^T * y
    """
    A = X.T @ X
    B = X.T @ y
    # Решаем систему линейных уравнений A * w = B
    w = np.linalg.solve(A, B)
    return w


def predict(X, w):
    """Вычисляет предсказания y_pred = X * w"""
    return X @ w


def calculate_r2(y_true, y_pred):
    """Вычисляет коэффициент детерминации R^2 для предсказаний модели"""
    ss_res = np.sum((y_true - y_pred) ** 2)  # сумма квадратов ошибок модели
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)  # общая сумма разброса данных
    return 1 - (ss_res / ss_tot)


#  --------------------------- ОБУЧЕНИЕ МОДЕЛЕЙ ---------------------------

# Истинные ответы для train и test
y_train = train_df[TARGET].values.astype(float)
y_test = test_df[TARGET].values.astype(float)

# Четыре набора признаков
models = {
    "model_1: 1 признак": ["Previous Scores"],
    "model_2: 2 признака": ["Hours Studied", "Previous Scores"],
    "model_3: все признаки": [
        "Hours Studied",
        "Previous Scores",
        cat_col,
        "Sleep Hours",
        "Sample Question Papers Practiced",
    ],
    "model_4: все признаки + Hours x Previous": [
        "Hours Studied",
        "Previous Scores",
        cat_col,
        "Sleep Hours",
        "Sample Question Papers Practiced",
        "Hours x Previous",
    ],
}
results = []
for name, features in models.items():
    X_train, X_test = build_matrices(features)
    w = fit_ols(X_train, y_train)

    y_train_pred = predict(X_train, w)
    y_test_pred = predict(X_test, w)
    r2_train = calculate_r2(y_train, y_train_pred)
    r2_test = calculate_r2(y_test, y_test_pred)
    results.append((name, r2_train, r2_test))

    print(f"\n{name}")
    print(f"  R2 train = {r2_train:.4f}, R2 test = {r2_test:.4f}")
    print(f"  Intercept: {w[0]:.4f}")
    for feat, coef in zip(features, w[1:]):
        print(f"  {feat}: {coef:.4f}")
#  --------------------------- СРАВНЕНИЕ МОДЕЛЕЙ ---------------------------
print("\n=== Итоговая таблица R2 ===")
print(
    pd.DataFrame(results, columns=["Модель", "R2 train", "R2 test"]).to_string(
        index=False
    )
)
plt.figure(figsize=(5, 5))
plt.scatter(y_test, predict(X_test, w), s=3, alpha=0.4)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r")
plt.xlabel("Факт")
plt.ylabel("Предсказание")
plt.title("Дополнительная модель: test")
plt.tight_layout()
plt.savefig("pred_vs_true.png")
plt.show()
