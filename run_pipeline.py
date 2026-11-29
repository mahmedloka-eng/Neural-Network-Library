import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent       

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


import numpy as np
import argparse
import yaml
import logging
import pickle
from data_pipeline.data_loader import DataLoader
from data_pipeline.preprocessing import Splitting, Scaler
from mini_li.mlp import Mlp
from mini_li.scheduler import LRScheduler
from mini_li.optimizer import *
from mini_li.train import Training
from utils.logger import setup_logger
from utils.plot import fig_curves, fig_cm




#load config 

def load_config(config_path):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

    



################################################
### Prepare the data

def prepare_data(config, logger, dataset_name):
    # load , split , scale, normalize
    loader = DataLoader(config)
    splitter = Splitting()

    logger.info(f"Loading dataset: {dataset_name}")

    #mnist
    if dataset_name == "mnist":

        train_data, test_data , classes = loader.load_dataset("mnist")
        x_train_full, y_train_full = train_data
        x_test, y_test = test_data

        split_config = config["data_config"].copy()
        split_config["test_perc"] = 0.0
        split_config["stratify"] = False


        x_train, y_train, x_val, y_val, _, _ = (
            splitter.split_train_val_test(
                x_train_full,
                y_train_full,
                split_config
            )
        )
        # Flatten images and normalize
        x_train = x_train.reshape(len(x_train), -1).astype(float) / 255.0
        x_val =  x_val.reshape(len(x_val), -1).astype(float) / 255.0
        x_test = x_test.reshape(len(x_test), -1).astype(float) / 255.0

    #breast_cancer
    elif dataset_name == "breast_cancer":
        (x, y), classes = loader.load_dataset("breast_cancer")

        x_train, y_train, x_val, y_val, x_test, y_test =(
            splitter.split_train_val_test(
                x,
                y,
                config["data_config"]
            )
        )
        # Fit scaler only on training data.

        scaler = Scaler()
        scaler.fit(x_train)

        x_train = scaler.transform(x_train)
        x_val = scaler.transform(x_val)
        x_test = scaler.transform(x_test)

    #bike_sharing
    elif dataset_name == "bike_sharing":
        (x ,y) = loader.load_dataset("bike_sharing")

        split_config = config["data_config"].copy()
        split_config["stratify"] = False
        split_config["time_ordered"] = True

        x_train, y_train, x_val, y_val, x_test, y_test = splitter.split_train_val_test(
            x, y, split_config
        )

        scaler = Scaler()
        scaler.fit(x_train)

        x_train = scaler.transform(x_train)
        x_val = scaler.transform(x_val)
        x_test = scaler.transform(x_test)

        classes = None

    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    logger.info(f"Train X: {x_train.shape}, y: {y_train.shape}")
    logger.info(f"Val   X: {x_val.shape}, y: {y_val.shape}")
    logger.info(f"Test  X: {x_test.shape}, y: {y_test.shape}")

    return {
        "x_train": x_train,
        "y_train": y_train,
        "x_val": x_val,
        "y_val": y_val,
        "x_test": x_test,
        "y_test": y_test,
        "classes": classes,
        "scaler": scaler if dataset_name in ["breast_cancer", "bike_sharing"] else None
    } 

################################################
### Data pipeline 
def run_data_pipeline(config, logger, datasets):

    logger.info("#" * 50)
    logger.info(f"Data Pipeline")
    logger.info("#" * 50)

    prepared_data = {}

    for dataset_name in datasets:
        prepared_data[dataset_name] = prepare_data(
            config,
            logger,
            dataset_name,
        )

    return prepared_data



################################################
### Build the model

def build_model(config, dataset_name, arch, input_size):

    arch_config = config["architectures"][arch][dataset_name]

    layers = list(arch_config["layers"])
    layers[0] = input_size

    optimizer_name = arch_config.get("optimizer", "adam").lower()

    optimizers = {
        "adam": Adam,
        "sgd": SGD,
        "momentum": Momentum
    }

    if optimizer_name not in optimizers:
        raise ValueError(f"Invalid Optimizer: {optimizer_name}")

    model = Mlp(
        layer_size = layers,
        activation = arch_config["activations"],
        lr = arch_config.get("learning_rate", 0.001),
        dropout_rate = arch_config.get("dropout_rate", 0.0),
        r_lambda = arch_config.get("r_lambda", 0.0),
        optimizer_name = optimizers[optimizer_name],
        regularization = arch_config.get("regularization")
    )

    return model, arch_config


#######################################################
# Save and load model weights

def save_model(model, model_path):

    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    params = list(model.params())

    weights = {
        f"param_{i}": param.data
        for i, param in enumerate(params)
    }

    np.savez(model_path, **weights)


def load_model_weights(model, model_path):

    params = list(model.params())

    with np.load(model_path) as weights:

        if len(weights.files) != len(params):
            raise ValueError("Saved parameters do not match the model.")

        for i, param in enumerate(params):
            key = f"param_{i}"

            if weights[key].shape != param.data.shape:
                raise ValueError(f"Shape mismatch for {key}")

            param.data[...] = weights[key]




################################################
### Train pipeline

def run_training_pipeline(config, logger, dataset_name, arch, prepared_data= None):
    
    logger.info("#" * 50)
    logger.info(f"Training: {arch} on {dataset_name}")
    logger.info("#" * 50)

    if prepared_data is None:
        data = prepare_data(config, logger, dataset_name)
    else:
        data = prepared_data[dataset_name]


    model, arch_config = build_model(
        config,
        dataset_name,
        arch,
        data["x_train"].shape[1]
    )

    loss_name = arch_config["loss"].lower()

    scheduler_name = arch_config.get("scheduler")
    scheduler = None


    if scheduler_name:
        schedulers = {
            "constant": LRScheduler.constant,
            "step_decay": LRScheduler.step_decay,
            "exponential_decay": LRScheduler.exponential_decay,
            "cosine_annealing": LRScheduler.cosine_annealing
        }

        if scheduler_name not in schedulers:
            raise ValueError(f"Unknown scheduler: {scheduler_name}")

        scheduler = schedulers[scheduler_name]

    trainer = Training(
        model= model,
        loss_n= loss_name,
        batch_size= arch_config.get("batch_size", 32),
        epochs= arch_config.get("epochs", 50),
        scheduler= scheduler,
        scheduler_kwargs= arch_config.get("scheduler_kwargs", {})
    )

    trainer.train(
        data["x_train"],
        data["y_train"],
        data["x_val"],
        data["y_val"]
    )

    # plo
    history = {
        "train_loss": trainer.train_loss_history,
        "val_loss": trainer.val_loss_history,
        "train_acc": trainer.train_acc_history,
        "val_acc": trainer.val_acc_history,
    }
    plots_dir = Path(config["results_dir"])
    fig_curves(history).savefig(plots_dir / f"{arch}_{dataset_name}_curves.png", dpi=150)


    model_path = Path(config["models_dir"])  / f"{arch}_{dataset_name}.npz"

    save_model(model, model_path)

    logger.info(f"Model weights saved: {model_path}")

    return model, trainer

################################################
################################################

def run_evaluation_pipeline(
    config,
    logger,
    dataset_name,
    arch,
    prepared_data=None
):
    
    logger.info("#" * 50)
    logger.info(f"Evaluation: {arch} on {dataset_name}")
    logger.info("#" * 50)

    if prepared_data is None:
        data = prepare_data(config, logger, dataset_name)
    else:
        data = prepared_data[dataset_name]

    #the model
    model, arch_config = build_model(
        config,
        dataset_name,
        arch,
        data["x_train"].shape[1]
    )

    model_path = (Path(config["models_dir"])) / f"{arch}_{dataset_name}.npz"

    if not model_path.exists():
        raise FileNotFoundError(f"model weights not found: {model_path}")

    load_model_weights(model, model_path)


    logger.info(f"Model weights loaded: {model_path}")

    trainer = Training(
        model= model,
        loss_n= arch_config["loss"].lower(),
        batch_size= arch_config.get("batch_size", 32),
        epochs= arch_config.get("epochs", 50)
    )

    results = trainer.evaluate(
        data["x_test"],
        data["y_test"]
    )

    if "confusion_matrix" in results:
        labels = [str(c) for c in data["classes"]]
        fig_cm(results["confusion_matrix"], labels).savefig(
            Path(config["results_dir"]) / f"{arch}_{dataset_name}_cm.png", dpi=150)

    # Display results
    logger.info("Test results")

    for metric, value in results.items():
        logger.info("%s: %s", metric, value)


    return results
################################################

def run_all_pipeline(config, logger, datasets, architectures):

    prepared_data = run_data_pipeline(config, logger, datasets)

    all_results = {}

    for arch in architectures:
        for dataset_name in datasets:

            run_training_pipeline(
                config,
                logger,
                dataset_name,
                arch,
                prepared_data
            )

            results =  run_evaluation_pipeline(
                config,
                logger,
                dataset_name,
                arch,
                prepared_data
            )

            all_results[f"{arch}_{dataset_name}"] =results

    results_dir = Path(config["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    with open(results_dir / "all_results.pkl", "wb") as f:
        pickle.dump(all_results, f)

    logger.info("#" * 50)
    logger.info("PIPELINE COMPLETE!")
    logger.info("#" * 50)


################################################
####


def main():
    parser = argparse.ArgumentParser(
        description= "Training Pipeline",
        formatter_class= argparse.RawDescriptionHelpFormatter,
        epilog= ""
    )
    parser.add_argument(
        '--mode',
        choices= ['all', 'data', 'train', 'evaluate'],
        required= True
    )

    parser.add_argument(
        '--dataset',
        choices= ["mnist", "breast_cancer", "bike_sharing"]

    )

    parser.add_argument(
        "--arch",
        choices= ["simple", "deep"]
    )
    
    parser.add_argument(
        "--config",
    default=str(ROOT / "config" / "config.yaml")
    )

    parser.add_argument(
        '--log-level',
        choices= ["DEBUG", "INFO", "WARNING", "ERROR"],
        default= "INFO"
    )

    args = parser.parse_args() 

    if args.mode in ("train", "evaluate"):
        if not args.dataset or not args.arch:
            parser.error(
                "--dataset and --arch are requird fro train or evaluate"
            )

    config = load_config(args.config)
    np.random.seed(config["data_config"]["random_state"])
    logger = setup_logger(ROOT / config["logs_dir"], args.log_level)


    for dirr in ("data_dir", "models_dir", "results_dir", "logs_dir"):
        config[dirr] = str(ROOT / config[dirr])
        Path(config[dirr]).mkdir(parents = True, exist_ok = True)    


    datasets = [args.dataset] if args.dataset else config.get("selected_datasets",["mnist", "breast_cancer"])

    architectures = [args.arch] if args.arch else config.get("selected_architectures", ["simple"])

    try:
        if args.mode == "all":
            run_all_pipeline(config, logger, datasets, architectures)
        elif args.mode == "data":
            run_data_pipeline(config, logger, datasets)
        elif args.mode == "train":
            run_training_pipeline(config, logger, args.dataset, args.arch)
        elif args.mode == "evaluate":
            run_evaluation_pipeline(config, logger, args.dataset, args.arch)
    except Exception as e:
        logger.exception(f"Pipeline failed")
        sys.exit(1)




if __name__ == "__main__":
    main()





