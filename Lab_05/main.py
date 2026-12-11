import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

np.random.seed(2024)

df = pd.read_csv("DATA (1).csv")

df.columns = df.columns.str.strip()

print("--------- Первые 5 строк таблицы ---------")
print(df.head())
print("--------- Информация о таблице ---------")
print(df.info())
print("--------- Пропущенные значения ---------")
print(df.isna().sum())

# --------------------------- ПРЕДОБРАБОТКА И ЦЕЛЕВАЯ ПЕРЕМЕННАЯ ---------------------------

for id_col in ["STUDENT ID", "STUDENTID"]:
    if id_col in df.columns:
        df = df.drop(columns=[id_col])
        print(f"\nСтолбец '{id_col}' удалён из признаков.")

# столбцы кодируем в числа
cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])
    unique_vals = sorted(df[col].unique())
    df[col] = df[col].map({val: idx for idx, val in enumerate(unique_vals)})

# NaN - заполняем модой
for col in df.columns:
    if df[col].isna().sum() > 0:
        df[col] = df[col].fillna(df[col].mode()[0])

# Вводим бинарную целевую переменную:
# 0..2 (Fail, DD, DC) -> 0 (неуспешный), 3..7 (CC..AA) -> 1 (успешный)
TARGET = "Success"
df[TARGET] = (df["GRADE"] >= 3).astype(int)

print("\nРаспределение исходных оценок GRADE:")
print(df["GRADE"].value_counts().sort_index())
print(
    "\nРаспределение бинарной целевой переменной Success (0 - неуспешный, 1 - успешный):"
)
print(df[TARGET].value_counts().sort_index())

# удаляем исходный GRADE, чтобы исключить утечку целевой переменной
df = df.drop(columns=["GRADE"])

# --------------------------- СТАТИСТИКА ---------------------------

print("\n-------- Статистика по признакам ---------")
print(df.describe())

quantiles = [0.05, 0.25, 0.5, 0.75, 0.95]
print("\n-------- Квантили по признакам ---------")
print(df.quantile(quantiles))

# --------------------------- ОТБОР sqrt(n) ПРИЗНАКОВ И РАЗДЕЛЕНИЕ 80/20 ---------------------------

all_features = [col for col in df.columns if col != TARGET]
n_total_features = len(all_features)

# количество отбираемых признаков sqrt(n)
n_selected = max(1, int(np.round(np.sqrt(n_total_features))))

# Случайно выбираем признаки
selected_features = np.random.choice(
    all_features, size=n_selected, replace=False
).tolist()
print(f"\nВсего признаков: {n_total_features}, отобрано sqrt(n) = {n_selected}:")
print(selected_features)

# 80/20
idx = np.random.permutation(len(df))
n_test = int(0.2 * len(df))
test_df = df.iloc[idx[:n_test]].reset_index(drop=True)
train_df = df.iloc[idx[n_test:]].reset_index(drop=True)

print(f"\nTrain: {len(train_df)} строк, Test: {len(test_df)} строк")


# --------------------------- НЕБИНАРНОЕ ДЕРЕВО РЕШЕНИЙ C4.5 ---------------------------


class TreeNode:
    """Узел небинарного дерева решений."""

    def __init__(self, feature=None, prediction=1, prob=0.5, samples=0):
        self.feature = feature  # имя признака проверки в узле
        self.children = (
            {}
        )  # рёбра дерева: словарь {значение_признака: дочерний TreeNode}
        self.prediction = prediction  # предсказание
        self.prob = prob  # вероятность класса 1
        self.samples = samples  # количество строк в узле


def info_entropy(y):
    """Вычисляет энтропию Info(T) по формуле методички:
    Info(T) = - sum( (freq(Cj, T) / |T|) * log2(freq(Cj, T) / |T|) )."""
    n = len(y)
    if n == 0:
        return 0.0

    # вычисляем доли класса 1 и класса 0
    p1 = np.sum(y == 1) / n
    p0 = 1.0 - p1

    h = 0.0
    # 0 * log2(0) = 0, логарифм берём только при ненулевой доле
    if p1 > 0:
        h -= p1 * np.log2(p1)
    if p0 > 0:
        h -= p0 * np.log2(p0)
    return h


def gain_ratio(X_col, y):
    """Вычисляет нормированный прирост информации Gain_ratio(X) алгоритма C4.5:
    Gain_ratio(X) = (Info(T) - Info_X(T)) / split_info(X)."""
    n = len(y)
    if n == 0:
        return 0.0

    # 1. Энтропия текущего множества T до разбиения
    parent_info = info_entropy(y)
    values = np.unique(X_col)

    info_x = 0.0  # условная энтропия Info_X(T)
    split_info = 0.0  # потенциальная информация разбиения split_info(X)

    for val in values:
        mask = X_col == val
        y_sub = y[mask]
        weight = len(y_sub) / n  # доля примеров |T_i| / |T|
        info_x += weight * info_entropy(y_sub)
        if weight > 0:
            split_info -= weight * np.log2(weight)
    # если все объекты имеют одно значение признака, split_info == 0
    if split_info <= 1e-12:
        return 0.0

    # 3. Итоговый нормированный прирост информации
    return (parent_info - info_x) / split_info


def build_tree(X_df, y, available_features, depth=0, max_depth=4, min_samples_split=5):
    """Рекурсивно строит небинарное дерево решений C4.5 сверху вниз."""
    n_samples = len(y)
    # Оцениваем долю успешных студентов (класс 1) и мажоритарный класс в текущем узле
    prob_1 = float(np.sum(y == 1) / n_samples) if n_samples > 0 else 0.5
    majority_class = 1 if prob_1 >= 0.5 else 0

    # Создаём узел как лист
    node = TreeNode(
        feature=None,
        prediction=majority_class,
        prob=prob_1,
        samples=n_samples,
    )

    # Остановится, если
    # 1) все примеры в узле одного класса (энтропия == 0);
    # 2) закончились доступные признаки;
    # 3) достигнута максимальная глубина;
    # 4) примеров в узле меньше минимального порога для разбиения.
    if (
        len(np.unique(y)) == 1
        or len(available_features) == 0
        or depth >= max_depth
        or n_samples < min_samples_split
    ):
        return node

    # Перебираем все оставшиеся признаки и ищем максимум прироста информации
    best_feature = None
    best_ratio = -1.0
    for feat in available_features:
        ratio = gain_ratio(X_df[feat].values, y)
        if ratio > best_ratio:
            best_ratio = ratio
            best_feature = feat

    if best_feature is None or best_ratio <= 1e-9:
        return node

    # Превращаем узел во внутренний узел проверки по лучшему признаку
    node.feature = best_feature
    remaining_features = [f for f in available_features if f != best_feature]

    # для каждого уникального значения признака создаём отдельную ветвь
    unique_vals = np.unique(X_df[best_feature].values)
    for val in unique_vals:
        mask = X_df[best_feature].values == val
        X_sub = X_df.loc[mask].reset_index(drop=True)
        y_sub = y[mask]

        # Рекурсивно строим поддерево для подмножества T_i
        node.children[val] = build_tree(
            X_sub,
            y_sub,
            remaining_features,
            depth=depth + 1,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
        )

    return node


def predict_proba_one(node, row):
    """Спускает один объект по ветвям дерева и возвращает вероятность класса 1."""
    curr = node
    while curr.feature is not None:
        val = row[curr.feature]
        if val in curr.children:
            curr = curr.children[val]
        else:
            break
    return curr.prob


def predict_proba_tree(root, X_df):
    """Возвращает массив предсказанных вероятностей класса 1 для всей таблицы X_df."""
    probs = np.zeros(len(X_df), dtype=float)
    for i in range(len(X_df)):
        probs[i] = predict_proba_one(root, X_df.iloc[i])
    return probs


def print_tree(node, indent="", branch_val="ROOT"):
    """Выводит покрывающий набор конъюнкций в консоль."""
    if node.feature is None:
        print(
            f"{indent}[{branch_val}] -> Лист: class={node.prediction}, "
            f"p(1)={node.prob:.2f}, samples={node.samples}"
        )
    else:
        print(
            f"{indent}[{branch_val}] -> Признак '{node.feature}' "
            f"(samples={node.samples}, p(1)={node.prob:.2f})"
        )
        for val, child in sorted(node.children.items()):
            print_tree(child, indent + "    ", branch_val=f"= {val}")


# ---------------------------ОЦЕНКА МЕТРИК И КРИВЫХ AUC-ROC / AUC-PR ---------------------------


def confusion_matrix_manual(y_true, y_pred):
    """Строит матрицу ошибок [[TN, FP], [FN, TP]]."""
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


def trapezoidal_auc(x, y):
    """Вычисляет площадь под кривой (AUC) методом трапеций."""
    area = 0.0
    for i in range(len(x) - 1):
        area += (x[i + 1] - x[i]) * (y[i + 1] + y[i]) / 2.0
    return area


def compute_roc_curve_manual(y_true, y_prob):
    """Вычисляет точки (FPR, TPR) и площадь AUC-ROC."""
    thresholds = np.sort(np.unique(y_prob))[::-1]
    thresholds = np.concatenate(([np.inf], thresholds, [-np.inf]))

    fpr_list = []
    tpr_list = []

    total_pos = np.sum(y_true == 1)  # TP + FN
    total_neg = np.sum(y_true == 0)  # TN + FP

    for th in thresholds:
        y_pred = (y_prob >= th).astype(int)
        cm = confusion_matrix_manual(y_true, y_pred)
        fp = cm[0, 1]
        tp = cm[1, 1]

        tpr = tp / total_pos if total_pos > 0 else 0.0
        fpr = fp / total_neg if total_neg > 0 else 0.0

        fpr_list.append(fpr)
        tpr_list.append(tpr)

    fpr_arr = np.array(fpr_list, dtype=float)
    tpr_arr = np.array(tpr_list, dtype=float)
    auc_roc = trapezoidal_auc(fpr_arr, tpr_arr)
    return fpr_arr, tpr_arr, auc_roc


def compute_pr_curve_manual(y_true, y_prob):
    """Вычисляет точки (Recall, Precision) и площадь AUC-PR вручную."""
    thresholds = np.sort(np.unique(y_prob))[::-1]

    recall_list = [0.0]
    precision_list = [1.0]

    total_pos = np.sum(y_true == 1)

    for th in thresholds:
        y_pred = (y_prob >= th).astype(int)
        cm = confusion_matrix_manual(y_true, y_pred)
        fp = cm[0, 1]
        tp = cm[1, 1]

        recall = tp / total_pos if total_pos > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0

        recall_list.append(recall)
        precision_list.append(precision)

    recall_arr = np.array(recall_list, dtype=float)
    precision_arr = np.array(precision_list, dtype=float)
    auc_pr = trapezoidal_auc(recall_arr, precision_arr)
    return recall_arr, precision_arr, auc_pr


# --------------------------- ОБУЧЕНИЕ И ОЦЕНКА ДЕРЕВА ---------------------------

# Оставляем только случайно отобранные признаков
X_train_df = train_df[selected_features]
y_train = train_df[TARGET].values.astype(int)

X_test_df = test_df[selected_features]
y_test = test_df[TARGET].values.astype(int)

# Строим небинарное дерево C4.5 на обучающей выборке
# (max_depth и min_samples_split защищают от переобучения при небинарных ветвлениях)
tree_root = build_tree(
    X_train_df,
    y_train,
    available_features=selected_features,
    max_depth=3,
    min_samples_split=10,
)

print("\n--------- Структура построенного небинарного дерева C4.5 ---------")
print_tree(tree_root)

# Получаем вероятности класса 1 и бинарные предсказания при стандартном пороге 0.5
y_train_prob = predict_proba_tree(tree_root, X_train_df)
y_test_prob = predict_proba_tree(tree_root, X_test_df)

y_train_pred = (y_train_prob >= 0.5).astype(int)
y_test_pred = (y_test_prob >= 0.5).astype(int)

# Считаем матрицы ошибок и метрики для train и test
cm_train = confusion_matrix_manual(y_train, y_train_pred)
cm_test = confusion_matrix_manual(y_test, y_test_pred)

acc_train, prec_train, rec_train, f1_train = calculate_metrics(cm_train)
acc_test, prec_test, rec_test, f1_test = calculate_metrics(cm_test)

# Строим ROC и PR кривые и вычисляем площади AUC-ROC и AUC-PR на тестовой выборке
fpr, tpr, auc_roc = compute_roc_curve_manual(y_test, y_test_prob)
rec_curve, prec_curve, auc_pr = compute_pr_curve_manual(y_test, y_test_prob)

print("\n=== Итоговая оценка модели на train и test ===")
metrics_table = pd.DataFrame(
    [
        ("Train", acc_train, prec_train, rec_train, f1_train, "-"),
        (
            "Test",
            acc_test,
            prec_test,
            rec_test,
            f1_test,
            f"{auc_roc:.4f} / {auc_pr:.4f}",
        ),
    ],
    columns=[
        "Выборка",
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score",
        "AUC-ROC / AUC-PR",
    ],
)
print(metrics_table.to_string(index=False))

print("\nМатрица ошибок на test ([[TN, FP], [FN, TP]]):")
print(cm_test)

# --------------------------- ВИЗУАЛИЗАЦИЯ МАТРИЦЫ ОШИБОК И КРИВЫХ AUC-ROC / AUC-PR ---------------------------

plt.figure(figsize=(5, 4.5))
plt.imshow(cm_test, cmap="Blues")
plt.title(f"Матрица ошибок на test\nAcc={acc_test:.3f}, F1={f1_test:.3f}")
plt.xticks([0, 1], ["0", "1"])
plt.yticks([0, 1], ["0", "1"])
plt.xlabel("Предсказание")
plt.ylabel("Факт")
for i in range(2):
    for j in range(2):
        color = "white" if cm_test[i, j] > cm_test.max() / 2 else "black"
        plt.text(
            j, i, str(cm_test[i, j]), ha="center", va="center", color=color, fontsize=12
        )
plt.tight_layout()
plt.savefig("dt_confusion_matrix.png")
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# ROC-кривая (TPR от FPR)
axes[0].plot(
    fpr, tpr, marker="o", linewidth=2, label=f"Дерево C4.5 (AUC-ROC = {auc_roc:.4f})"
)
axes[0].plot([0, 1], [0, 1], "k--", alpha=0.6, label="Случайный классификатор (0.50)")
axes[0].set_xlabel("False Positive Rate (FPR)")
axes[0].set_ylabel("True Positive Rate (TPR)")
axes[0].set_title("ROC-кривая (Test)")
axes[0].grid(True, linestyle="--", alpha=0.5)
axes[0].legend()

# Precision-Recall кривая (Precision от Recall)
baseline_pr = np.mean(y_test)
axes[1].plot(
    rec_curve,
    prec_curve,
    marker="o",
    color="tab:green",
    linewidth=2,
    label=f"Дерево C4.5 (AUC-PR = {auc_pr:.4f})",
)
axes[1].axhline(
    baseline_pr,
    color="k",
    linestyle="--",
    alpha=0.6,
    label=f"Базовый уровень ({baseline_pr:.2f})",
)
axes[1].set_xlabel("Recall")
axes[1].set_ylabel("Precision")
axes[1].set_title("Precision-Recall кривая (Test)")
axes[1].set_xlim([0.0, 1.05])
axes[1].set_ylim([0.0, 1.05])
axes[1].grid(True, linestyle="--", alpha=0.5)
axes[1].legend()

plt.suptitle("Оценка качества небинарного дерева решений C4.5 (AUC-ROC и AUC-PR)")
plt.tight_layout()
plt.savefig("dt_roc_pr_curves.png")
plt.show()
