import numpy as np


def confusion_matrix(y_true, y_pred, n_classes):
    y_true = np.asarray(y_true).ravel().astype(int)
    y_pred = np.asarray(y_pred).ravel().astype(int)

    cm = np.zeros((n_classes, n_classes), dtype= int)
    np.add.at(cm, (y_true, y_pred), 1)

    return cm


def confusion_counts(y_true, y_pred, cls):

    t = (y_true == cls)
    p = (y_pred == cls)
    TP = np.sum(t & p)
    TN = np.sum(~t & ~p)
    FP = np.sum(~t & p)
    FN = np.sum(t & ~p)
    return TP, TN, FP, FN


def precision(TP, FP, eps=1e-15):
    return TP / (TP + FP + eps)


def recall(TP, FN, eps=1e-15):
    return TP / (TP + FN + eps)


def f1_score(p, r, beta=1.0, eps=1e-15):
    b2 = beta ** 2
    return (1 + b2) * p * r / (b2 * p + r + eps)

def classification_report(y_true, y_pred, n_classes, beta=1.0):
    y_true = np.asarray(y_true).ravel().astype(int)
    y_pred = np.asarray(y_pred).ravel().astype(int)

    precisions = []
    recalls = []
    f1s = []

    for c in range(n_classes):
        TP, TN, FP, FN = confusion_counts(y_true, y_pred, c)

        p = precision(TP, FP)
        r = recall(TP, FN)
        f = f1_score(p, r, beta)

        precisions.append(p)
        recalls.append(r)
        f1s.append(f)


    if n_classes == 2:

        return {"precision": precisions[1],
                "recall": recalls[1],
                "f1": f1s[1]}
    else:

        return {"precision": np.mean(precisions),
                "recall": np.mean(recalls),
                "f1": np.mean(f1s),
                "per_class_precision": precisions,
                "per_class_recall": recalls,
                "per_class_f1": f1s}

def r2(y, a):
    ss_res = np.sum((y - a) ** 2, axis = 0)
    ss_tot = np.sum((y - y.mean(axis= 0)) ** 2, axis= 0)


    return np.mean(1 - ss_res / ss_tot)


# y_true = [1, 0, 1, 1]
# y_pred = [1, 0, 0, 1]

# print(confusion_matrix(y_true, y_pred, 2))
# # [[1 0]
# #  [1 2]]

# rep = classification_report(y_true, y_pred, 2)
# print(rep["precision"], rep["recall"], rep["f1"])   # 1.0, 0.667, 0.8

# print(r2(np.array([[1.], [2.], [3.]]), np.array([[1.], [2.], [3.]])))   # 1.0