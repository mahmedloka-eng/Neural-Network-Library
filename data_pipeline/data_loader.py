import numpy as np
import gzip
import struct
import urllib.request
from pathlib import Path
from tqdm import tqdm
import zipfile


class DataLoader:
    def __init__(self, config):
        self.config = config

        self.data_dir = Path(config["data_dir"])
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def load_dataset(self, dataset_name="mnist"):

        if dataset_name == "mnist":
            return self._load_mnist()
        elif dataset_name == "breast_cancer":
            return self._load_breast_cancer()
        elif dataset_name == "bike_sharing":
            return self._load_bike_sharing()
        raise ValueError(f'Unknown dataset {dataset_name}')
    
    def _download_file(self, url, filepath, max_retries=3):

        for attempt in range(max_retries):
            try:
                with urllib.request.urlopen(url) as response:
                    total = int(response.headers.get("Content-Length", 0))

                    with open(filepath, "wb") as f, tqdm(
                        total=total,
                        unit="B",
                        unit_scale=True,
                        desc=filepath.name
                    ) as bar:

                        while True:
                            chunk = response.read(8192)

                            if not chunk:
                                break

                            f.write(chunk)
                            bar.update(len(chunk))

                return True

            except Exception as e:
                if attempt < max_retries - 1:
                    print(f"Retry {attempt + 1}/{max_retries}: {e}")
                else:
                    raise

        return False

    def _load_images(self, filepath):
        
        with gzip.open(filepath, "rb") as f:
            header = f.read(16)

            if len(header) != 16:
                raise ValueError(f"Invalid image file header: {filepath}")

            magic, num, rows, cols = struct.unpack(">IIII", header)
            
            images = np.frombuffer(f.read(), dtype=np.uint8).reshape(num, rows, cols)

        return images

    def _load_labels(self, filepath):
        with gzip.open(filepath, "rb") as f:
            header = f.read(8)

            if len(header) != 8:
                raise ValueError(f"Invalid label file header: {filepath}")

            magic, num = struct.unpack(">II", header)

            if magic != 2049:
                raise ValueError(
                    f"Invalid label file magic number: {magic}"
                )

            labels = np.frombuffer(f.read(), dtype=np.uint8)

        if labels.size != num:
            raise ValueError(
                f"Invalid number of labels in: {filepath}"
            )

        return labels

    def _load_mnist(self):
        dataset_config = self.config["datasets"]["mnist"]

        dataset_dir = self.data_dir / "mnist"
        dataset_dir.mkdir(parents=True, exist_ok=True)

        urls = dataset_config["urls"]
        filenames = dataset_config["files"]

        files = {}

        for file_type, url in urls.items():
            filepath = dataset_dir / filenames[file_type]

            if not filepath.exists():
                print(f"Downloading {file_type}...")
                self._download_file(url, filepath)

            files[file_type] = filepath

        X_train = self._load_images(files["train_images"])
        y_train = self._load_labels(files["train_labels"])

        X_test = self._load_images(files["test_images"])
        y_test = self._load_labels(files["test_labels"])

        if len(X_train) != len(y_train):
            raise ValueError("Training images and labels do not match.")

        if len(X_test) != len(y_test):
            raise ValueError("Testing images and labels do not match.")

        classes = dataset_config["classes"]

        return (X_train, y_train), (X_test, y_test), classes

    def _load_breast_cancer(self):

        dataset_config = self.config["datasets"]["breast_cancer"]

        dataset_dir = self.data_dir / "breast_cancer"
        dataset_dir.mkdir(parents= True, exist_ok= True)

        url = dataset_config["url"]["data"]
        filenames = dataset_config["files"]["data"]        

        filepath = dataset_dir / filenames

        if not filepath.exists():
            print(f"Downloading {filepath.name}")
            self._download_file(url, filepath)

        enc = dataset_config["target_encoding"]

        x = []
        y = []

        with open(filepath, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue

                parts = line.split(",")
                y.append(enc[parts[1]])
                x.append([float(v) for v in parts[2:]])
        x = np.array(x, dtype= float)
        y = np.array(y, dtype= int)


        classes = dataset_config["classes"]

        return (x, y) , classes

    def _load_bike_sharing(self):
        dataset_config = self.config["datasets"]["bike_sharing"]

        dataset_dir = self.data_dir / "bike_sharing"
        dataset_dir.mkdir(parents= True, exist_ok= True)

        archive_path = dataset_dir / dataset_config["files"]["archive"]
        filename = dataset_config["files"]["data"]
        filepath = dataset_dir / filename

        if not filepath.exists():

            if not archive_path.exists():
                print(f"Downloading {filename}...")
                self._download_file(dataset_config["url"], archive_path)

            with zipfile.ZipFile(archive_path, "r") as archive:
                archive.extract("hour.csv", dataset_dir)

        x = []   
        y = []

        feature_columns = dataset_config["feature_columns"]
        target_column = dataset_config["target_column"]

        with open(filepath, "r", encoding="utf-8") as f:
            header = f.readline().strip().split(",")

            feature_indices = [header.index(col) for col in feature_columns]
            target_index = header.index(target_column)

            for line in f:
                parts = line.strip().split(",")

                if len(parts) != len(header):
                    continue

                features = [float(parts[i]) for i in feature_indices]
                target = float(parts[target_index])

                x.append(features)
                y.append(target)

        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1, 1)

        if len(x) == 0:
            raise ValueError("Bike Sharing dataset is empty.")

        return (x, y) 