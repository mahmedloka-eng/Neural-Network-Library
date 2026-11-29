"""
Neural Network Library (Gradio UI)

Run:  python app.py
"""
import sys
import time
import pickle
import logging
import threading
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import yaml
import gradio as gr
from PIL import Image

from data_pipeline.data_loader import DataLoader
from data_pipeline.preprocessing import Splitting, Scaler
from mini_li.mlp import Mlp
from mini_li.train import Training
from mini_li.optimizer import Adam, SGD, Momentum
from mini_li.scheduler import LRScheduler
from utils.logger import setup_logger
from utils.plot import fig_curves, fig_cm, fig_roc, fig_actual_predicted, fig_residuals

# ====================================================================
# Config and logging
# ====================================================================
def load_config():
    with open(ROOT / "config" / "config.yaml") as f:
        cfg = yaml.safe_load(f)
    for key, default in (("data_dir", "data"), ("models_dir", "models"),
                         ("results_dir", "results"), ("logs_dir", "logs")):
        cfg[key] = str(ROOT / cfg.get(key, default))
        Path(cfg[key]).mkdir(parents=True, exist_ok=True)
    return cfg


CONFIG = load_config()
setup_logger(CONFIG["logs_dir"], "INFO", name="app")
logger = logging.getLogger("app")


class BufferHandler(logging.Handler):
    """Captures log records so the UI can show them live."""

    def __init__(self):
        super().__init__(logging.INFO)
        self.lines = []
        self.setFormatter(logging.Formatter(
            "%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S"))

    def emit(self, record):
        self.lines.append(self.format(record))

    def text(self):
        return "\n".join(self.lines[-300:])


# ====================================================================
# Constants and shared state
# ====================================================================
DATASETS = {
    "breast_cancer": {"out_dim": 1,  "out_act": "sigmoid", "loss": "bce", "task": "classification"},
    "mnist":         {"out_dim": 10, "out_act": "softmax", "loss": "cce", "task": "classification"},
    "bike_sharing":  {"out_dim": 1,  "out_act": "linear",  "loss": "mse", "task": "regression"},
}
OPTIMIZERS = {"adam": Adam, "sgd": SGD, "momentum": Momentum}
SCHEDULERS = {
    "constant": LRScheduler.constant,
    "step_decay": LRScheduler.step_decay,
    "exponential_decay": LRScheduler.exponential_decay,
    "cosine_annealing": LRScheduler.cosine_annealing,
}
HIDDEN_ACTS = ["relu", "tanh", "sigmoid", "linear"]

# The current model (trained or loaded) lives here.
STATE = {"model": None, "trainer": None, "scaler": None, "dataset": None,
         "layer_size": None, "acts": None, "hyper": None,
         "history": None, "test": None}


def to_jsonable(o):
    if isinstance(o, dict):
        return {k: to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    return o


def class_name(dataset, idx):
    if dataset == "breast_cancer":
        return "malignant (1)" if int(idx) == 1 else "benign (0)"
    return str(int(idx))


def require_model():
    if STATE["trainer"] is None:
        raise gr.Error("Train or load a model first.")


# ====================================================================
# Data: load -> split -> scale (cached so MNIST loads once)
# ====================================================================
_DATA_CACHE = {}


def get_data(dataset, seed, stratify):
    key = (dataset, int(seed), bool(stratify))
    if key in _DATA_CACHE:
        return _DATA_CACHE[key]

    loader = DataLoader(CONFIG)
    splitter = Splitting()
    cfg = dict(CONFIG["data_config"])
    cfg["random_state"] = int(seed)

    if dataset == "mnist":
        (x_full, y_full), (xte, yte), classes = loader.load_dataset("mnist")
        cfg["test_perc"] = 0.0
        cfg["stratify"] = False
        cfg["time_ordered"] = False
        xtr, ytr, xva, yva, _, _ = splitter.split_train_val_test(x_full, y_full, cfg)

        def flat(a):
            return a.reshape(len(a), -1).astype(float) / 255.0

        xtr, xva, xte = flat(xtr), flat(xva), flat(xte)
        scaler = None
    elif dataset == "breast_cancer":
        (x, y), classes = loader.load_dataset("breast_cancer")
        cfg["stratify"] = bool(stratify)
        cfg["time_ordered"] = False
        xtr, ytr, xva, yva, xte, yte = splitter.split_train_val_test(x, y, cfg)
        scaler = Scaler().fit(xtr)
        xtr, xva, xte = (scaler.transform(a) for a in (xtr, xva, xte))
    elif dataset == "bike_sharing":
        x, y = loader.load_dataset("bike_sharing")
        cfg["stratify"] = False
        cfg["time_ordered"] = True
        xtr, ytr, xva, yva, xte, yte = splitter.split_train_val_test(x, y, cfg)
        classes = None
        scaler = Scaler().fit(xtr)
        xtr, xva, xte = (scaler.transform(a) for a in (xtr, xva, xte))
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    data = {"xtr": xtr, "ytr": ytr, "xva": xva, "yva": yva,
            "xte": xte, "yte": yte, "classes": classes, "scaler": scaler}
    _DATA_CACHE[key] = data
    logger.info("data ready: %s | train %s | val %s | test %s",
                dataset, xtr.shape, xva.shape, xte.shape)
    return data


# ====================================================================
# Model
# ====================================================================
def build_model(dataset, hidden, hidden_act, optimizer, lr, dropout, reg, lam, input_size):
    ds = DATASETS[dataset]
    try:
        hid = [int(h) for h in str(hidden).replace(" ", "").split(",") if h]
    except ValueError:
        raise gr.Error("Hidden layers must be comma separated integers, e.g. 32,16")
    if any(h <= 0 for h in hid):
        raise gr.Error("Layer sizes must be greater than zero.")

    layer_size = [int(input_size)] + hid + [ds["out_dim"]]
    acts = [hidden_act] * len(hid) + [ds["out_act"]]
    reg = None if reg in (None, "none") else reg

    model = Mlp(layer_size=layer_size, activation=acts, lr=float(lr),
                dropout_rate=float(dropout), r_lambda=float(lam),
                optimizer_name=OPTIMIZERS[optimizer], regularization=reg)
    return model, layer_size, acts



# ====================================================================
# Tab 1: Train
# ====================================================================
def preset(dataset, arch):
    """Fills the form from config.yaml."""
    subset = 0
    try:
        a = CONFIG["architectures"][arch][dataset]
        hid_acts = a["activations"][:-1]
        act = hid_acts[0] if hid_acts and hid_acts[0] in HIDDEN_ACTS else "relu"
        return (",".join(str(x) for x in a["layers"][1:-1]), act,
                str(a.get("optimizer", "adam")).lower(),
                a.get("lr", a.get("learning_rate", 0.001)), a.get("epochs", 50),
                a.get("batch_size", 32), a.get("regularization") or "none",
                a.get("r_lambda", 0.0), a.get("dropout_rate", 0.0),
                a.get("scheduler") or "constant", subset)
    except Exception:
        return ("16", "relu", "adam", 0.001, 50, 32, "none", 0.0, 0.0,
                "constant", subset)


def train_fn(dataset, hidden, hidden_act, optimizer, lr, epochs, batch_size,
             reg, lam, dropout, sched, seed, stratify, subset):
    epochs, batch_size = int(epochs), int(batch_size)
    seed, subset = int(seed), int(subset or 0)
    buf = BufferHandler()
    logging.getLogger().addHandler(buf)
    result = {}

    def work():
        try:
            np.random.seed(seed)
            data = get_data(dataset, seed, stratify)
            xtr, ytr = data["xtr"], data["ytr"]
            if subset > 0:
                xtr, ytr = xtr[:subset], ytr[:subset]

            model, layer_size, acts = build_model(
                dataset, hidden, hidden_act, optimizer, lr,
                dropout, reg, lam, xtr.shape[1])

            sk = {}
            if sched == "cosine_annealing":
                sk = {"total_epochs": epochs}
            elif sched == "step_decay":
                sk = {"step_size": max(1, epochs // 3), "gamma": 0.5}

            trainer = Training(model, loss_n=DATASETS[dataset]["loss"],
                               batch_size=batch_size, epochs=epochs,
                               scheduler=SCHEDULERS[sched], scheduler_kwargs=sk)
            logger.info("architecture %s | activations %s | train samples %d",
                        layer_size, acts, len(xtr))

            t0 = time.time()
            trainer.train(xtr, ytr, data["xva"], data["yva"])
            secs = time.time() - t0

            hist = to_jsonable({"train_loss": trainer.train_loss_history,
                                "val_loss": trainer.val_loss_history,
                                "train_acc": trainer.train_acc_history,
                                "val_acc": trainer.val_acc_history})
            hyper = {"optimizer": optimizer, "lr": float(lr), "epochs": epochs,
                     "batch_size": batch_size,
                     "reg": None if reg == "none" else reg,
                     "lam": float(lam), "dropout": float(dropout),
                     "scheduler": sched, "seed": seed,
                     "stratify": bool(stratify), "subset": subset}
            STATE.update(model=model, trainer=trainer, scaler=data["scaler"],
                         dataset=dataset, layer_size=layer_size, acts=acts,
                         hyper=hyper, history=hist, test=None)
            result["secs"] = secs
            logger.info("training done in %.1fs", secs)
        except Exception as e:
            logger.exception("training failed")
            result["error"] = str(e) or repr(e)

    th = threading.Thread(target=work, daemon=True)
    th.start()
    while th.is_alive():
        yield buf.text(), None, "Training..."
        time.sleep(1.0)
    logging.getLogger().removeHandler(buf)

    if "error" in result:
        yield buf.text(), None, f"Error: {result['error']}"
        return

    h = STATE["history"]
    msg = (f"Done in {result['secs']:.1f}s | layers {STATE['layer_size']} | "
           f"final train loss {h['train_loss'][-1]:.4f}")
    if h.get("val_acc"):
        msg += f" | val acc {h['val_acc'][-1]:.2f}%"
    elif h.get("val_loss"):
        msg += f" | val loss {h['val_loss'][-1]:.4f}"
    yield buf.text(), fig_curves(h), msg


# ====================================================================
# Tab 2: Evaluate (test set)
# ====================================================================
def evaluate_fn():
    require_model()
    hyper = STATE["hyper"]
    data = get_data(STATE["dataset"], hyper["seed"], hyper["stratify"])
    trainer = STATE["trainer"]

    res = trainer.evaluate(data["xte"], data["yte"])
    STATE["test"] = to_jsonable(res)
    logger.info("TEST %s", {k: v for k, v in STATE["test"].items()
                            if not isinstance(v, list)})

    scalars = [[k, round(float(v), 4)] for k, v in res.items()
               if k != "confusion_matrix" and not k.startswith("per_class")]

    per_class = []
    if "per_class_precision" in res:
        for i, (p, r, f) in enumerate(zip(res["per_class_precision"],
                                          res["per_class_recall"],
                                          res["per_class_f1"])):
            per_class.append([i, round(float(p), 4), round(float(r), 4), round(float(f), 4)])

    cm_fig = None
    roc = None

    if DATASETS[STATE["dataset"]]["task"] == "classification":
        if STATE["dataset"] == "breast_cancer":
            labels = ["benign (0)", "malignant (1)"]
        else:
            labels = [str(c) for c in data["classes"]]

        if "confusion_matrix" in res:
            cm_fig = fig_cm(res["confusion_matrix"], labels)

        if STATE["dataset"] == "breast_cancer":
            scores = trainer.predict_proba(data["xte"]).ravel()
            roc = fig_roc(np.asarray(data["yte"]).astype(int).ravel(), scores)
    else:
        predictions = trainer.predict(data["xte"])
        cm_fig = fig_actual_predicted(data["yte"], predictions)
        roc = fig_residuals(data["yte"], predictions)

    summary = (f"**{STATE['dataset']}** | test samples: {len(data['yte'])} | "
               f"layers {STATE['layer_size']}")
    return summary, scalars, per_class, cm_fig, roc


# Tab 3: Save / Load (pickle of plain data, never of objects)
# ====================================================================
def save_fn():
    if STATE["model"] is None:
        raise gr.Error("Nothing to save. Train a model first.")
    sc = STATE["scaler"]
    bundle = {
        "dataset": STATE["dataset"],
        "layer_size": STATE["layer_size"],
        "activations": STATE["acts"],
        "weights": [(np.array(l.w.data), np.array(l.b.data))
                    for l in STATE["model"].layers],
        "scaler": None if sc is None else {"mean": sc.mean, "std": sc.std},
        "hyper": STATE["hyper"],
        "history": STATE["history"],
        "test": STATE["test"],
    }
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = Path(CONFIG["models_dir"]) / f"{STATE['dataset']}_{stamp}.pkl"
    with open(path, "wb") as f:
        pickle.dump(bundle, f)
    logger.info("model saved: %s", path)
    return str(path), f"Saved: `{path}`"


def load_fn(f):
    if f is None:
        raise gr.Error("Upload a .pkl file first.")
    path = f if isinstance(f, str) else f.name
    with open(path, "rb") as fh:
        b = pickle.load(fh)          # only load files you created yourself

    h = b["hyper"]
    ds = b["dataset"]
    model = Mlp(layer_size=b["layer_size"], activation=b["activations"],
                lr=h["lr"], dropout_rate=h["dropout"], r_lambda=h["lam"],
                optimizer_name=OPTIMIZERS[h["optimizer"]], regularization=h["reg"])
    for layer, (w, bias) in zip(model.layers, b["weights"]):
        layer.w.data[...] = w
        layer.b.data[...] = bias

    scaler = None
    if b.get("scaler"):
        scaler = Scaler()
        scaler.mean, scaler.std = b["scaler"]["mean"], b["scaler"]["std"]

    trainer = Training(model, loss_n=DATASETS[ds]["loss"],
                       batch_size=h["batch_size"], epochs=h["epochs"])
    STATE.update(model=model, trainer=trainer, scaler=scaler, dataset=ds,
                 layer_size=b["layer_size"], acts=b["activations"], hyper=h,
                 history=b["history"], test=b.get("test"))
    logger.info("model loaded: %s", path)
    return f"Loaded **{ds}** | layers {b['layer_size']}", fig_curves(b["history"])


# ====================================================================
# Tab 4: Predict from a CSV (works for any loaded model)
# ====================================================================
def predict_csv_fn(f):
    require_model()
    if f is None:
        raise gr.Error("Upload a CSV file first.")
    path = f if isinstance(f, str) else f.name

    arr = np.genfromtxt(path, delimiter=",")
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if np.isnan(arr[0]).all():
        arr = arr[1:]

    if arr.size == 0 or not np.isfinite(arr).all():
        raise gr.Error("The CSV must contain numeric feature values only.")

    n_in = STATE["layer_size"][0]
    if arr.shape[1] != n_in:
        raise gr.Error(f"Expected {n_in} numeric columns, the file has {arr.shape[1]}.")

    if STATE["scaler"] is not None:
        x = STATE["scaler"].transform(arr)
    elif STATE["dataset"] == "mnist":
        x = arr / 255.0
    else:
        x = arr

    p = STATE["trainer"].predict_proba(x)
    rows = []

    if DATASETS[STATE["dataset"]]["task"] == "regression":
        for i in range(min(len(p), 500)):
            rows.append([i, round(float(p[i, 0]), 2), "N/A"])
    else:
        for i in range(min(len(p), 500)):
            if p.shape[1] == 1:
                prob = float(p[i, 0])
                idx = int(prob >= 0.5)
                conf = prob if idx == 1 else 1 - prob
            else:
                idx = int(np.argmax(p[i]))
                conf = float(p[i, idx])
            rows.append([i, class_name(STATE["dataset"], idx), round(conf, 4)])

    return rows


# Tab 5: Predict a handwritten digit (MNIST models only)
# ====================================================================
def prep_digit(img):
    """Converts a drawing or photo into a 28x28 MNIST-style array."""
    if isinstance(img, dict):                       # sketchpad value
        img = img.get("composite")
    if img is None:
        raise gr.Error("Draw a digit or upload an image first.")

    img = np.asarray(img)
    if img.ndim == 3 and img.shape[2] == 4:         # RGBA: flatten onto white
        a = img[..., 3:4] / 255.0
        img = img[..., :3] * a + 255 * (1 - a)
    gray = img.mean(axis=2) if img.ndim == 3 else img.astype(float)

    if gray.mean() > 127:                           # light background: invert
        gray = 255 - gray

    ys, xs = np.where(gray > 40)                    # bounding box of the digit
    if len(ys) == 0:
        raise gr.Error("No digit found in the image.")
    gray = gray[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    h, w = gray.shape
    s = 20 / max(h, w)
    small = Image.fromarray(gray.astype("uint8")).resize(
        (max(1, round(w * s)), max(1, round(h * s))))
    canvas = Image.new("L", (28, 28), 0)
    canvas.paste(small, ((28 - small.width) // 2, (28 - small.height) // 2))
    return np.asarray(canvas, dtype=float)


def predict_digit_fn(sketch, upload):
    require_model()
    if STATE["dataset"] != "mnist":
        raise gr.Error("The current model is not an MNIST model.")

    img = upload if upload is not None else sketch
    digit = prep_digit(img)
    x = (digit / 255.0).reshape(1, -1)
    p = STATE["trainer"].predict_proba(x).ravel()
    return {str(i): float(p[i]) for i in range(10)}, digit.astype("uint8")


# ====================================================================
# Tab 6: Logs
# ====================================================================
def list_logs():
    return sorted(p.name for p in Path(CONFIG["logs_dir"]).glob("*.log"))


def read_log(name):
    if not name:
        return ""
    text = (Path(CONFIG["logs_dir"]) / name).read_text(encoding="utf-8", errors="ignore")
    return "\n".join(text.splitlines()[-300:])


def refresh_logs():
    files = list_logs()
    last = files[-1] if files else None
    return gr.update(choices=files, value=last), read_log(last)


# ====================================================================
# UI
# ====================================================================
ARCHS = list(CONFIG.get("architectures", {"simple": {}}))
P0 = preset("breast_cancer", ARCHS[0])

with gr.Blocks(title="Neural Network Library") as demo:
    gr.Markdown("# Neural Network Library\n"
                "Pick a dataset and an architecture, then train, evaluate, save and predict.")

    with gr.Tab("1 - Train"):
        with gr.Row():
            with gr.Column(scale=1):
                dataset = gr.Dropdown(list(DATASETS), value="breast_cancer", label="Dataset")
                arch = gr.Dropdown(ARCHS, value=ARCHS[0], label="Preset (from config.yaml)")
                hidden = gr.Textbox(value=P0[0], label="Hidden layers (comma separated)")
                hidden_act = gr.Dropdown(HIDDEN_ACTS, value=P0[1], label="Hidden activation")
                optimizer = gr.Dropdown(list(OPTIMIZERS), value=P0[2], label="Optimizer")
                lr = gr.Number(value=P0[3], label="Learning rate")
                epochs = gr.Number(value=P0[4], label="Epochs", precision=0)
                batch = gr.Number(value=P0[5], label="Batch size", precision=0)
                reg = gr.Dropdown(["none", "L1", "L2"], value=P0[6], label="Regularization")
                lam = gr.Number(value=P0[7], label="Lambda (must be > 0 to have an effect)")
                dropout = gr.Slider(0, 0.7, value=P0[8], step=0.05, label="Dropout")
                sched = gr.Dropdown(list(SCHEDULERS), value=P0[9], label="LR scheduler")
                seed = gr.Number(value=42, label="Seed", precision=0)
                stratify = gr.Checkbox(value=True, label="Stratified split")
                subset = gr.Number(value=P0[10], precision=0,
                                   label="Use only the first N train samples (0 = all)")
                train_btn = gr.Button("Train", variant="primary")
            with gr.Column(scale=2):
                status = gr.Markdown("Ready.")
                log_box = gr.Textbox(label="Live log", lines=14, max_lines=14, interactive=False)
                curves = gr.Plot(label="Learning curves")

    with gr.Tab("2 - Evaluate (test set)"):
        eval_btn = gr.Button("Evaluate on test set", variant="primary")
        eval_summary = gr.Markdown()
        with gr.Row():
            metrics_df = gr.Dataframe(headers=["metric", "value"], interactive=False,
                                      label="Metrics")
            perclass_df = gr.Dataframe(headers=["class", "precision", "recall", "f1"],
                                       interactive=False, label="Per class (multi-class)")
        with gr.Row():
            cm_plot = gr.Plot(label="Confusion matrix / Actual vs predicted")
            roc_plot = gr.Plot(label="ROC curve / Residual plot")

    with gr.Tab("3 - Save / Load"):
        with gr.Row():
            with gr.Column():
                save_btn = gr.Button("Save current model", variant="primary")
                save_msg = gr.Markdown()
                save_file = gr.File(label="Download .pkl")
            with gr.Column():
                load_file = gr.File(label="Upload a saved .pkl", file_types=[".pkl"],
                                    type="filepath")
                load_btn = gr.Button("Load model")
                load_msg = gr.Markdown()
                load_curves = gr.Plot(label="Saved learning curves")

    with gr.Tab("4 - Predict (CSV)"):
        gr.Markdown("Upload a CSV with numeric feature columns only (no ID, no label). "
                    "The number of columns must match the model input: "
                     "30 for breast cancer, 784 for MNIST, 12 for Bike Sharing. "
                    "Bike Sharing columns must follow the feature order in config.yaml. "
                    "A header row is allowed.")
        pred_file = gr.File(label="CSV file", file_types=[".csv"], type="filepath")
        pred_btn = gr.Button("Predict")
        pred_df = gr.Dataframe(headers=["row", "prediction", "confidence (N/A for regression)"], interactive=False)

    with gr.Tab("5 - Predict digit (MNIST)"):
        gr.Markdown("Draw a digit or upload an image. The current model must be trained on "
                    "**mnist**. If both are provided, the uploaded image is used.")
        with gr.Row():
            sketch = gr.Sketchpad(label="Draw a digit")
            upload = gr.Image(label="Or upload an image",
                              sources=["upload", "clipboard"], type="numpy")
        digit_btn = gr.Button("Predict digit", variant="primary")
        with gr.Row():
            digit_label = gr.Label(num_top_classes=3, label="Prediction")
            digit_seen = gr.Image(label="What the model sees (28x28)", width=200, height=200)

    with gr.Tab("6 - Logs"):
        log_files = gr.Dropdown(list_logs(), value=(list_logs() or [None])[-1], label="Log file")
        log_refresh = gr.Button("Refresh")
        log_view = gr.Textbox(lines=22, max_lines=22, interactive=False, label="Log")

    # ---- wiring ----
    preset_out = [hidden, hidden_act, optimizer, lr, epochs, batch, reg, lam,
                  dropout, sched, subset]
    dataset.change(preset, [dataset, arch], preset_out)
    arch.change(preset, [dataset, arch], preset_out)

    train_btn.click(train_fn,
                    [dataset, hidden, hidden_act, optimizer, lr, epochs, batch,
                     reg, lam, dropout, sched, seed, stratify, subset],
                    [log_box, curves, status])
    eval_btn.click(evaluate_fn, None,
                   [eval_summary, metrics_df, perclass_df, cm_plot, roc_plot])
    save_btn.click(save_fn, None, [save_file, save_msg])
    load_btn.click(load_fn, [load_file], [load_msg, load_curves])
    pred_btn.click(predict_csv_fn, [pred_file], [pred_df])
    digit_btn.click(predict_digit_fn, [sketch, upload], [digit_label, digit_seen])
    log_refresh.click(refresh_logs, None, [log_files, log_view])
    log_files.change(read_log, [log_files], [log_view])


if __name__ == "__main__":
    demo.queue()
    demo.launch()