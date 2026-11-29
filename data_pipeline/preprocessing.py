import numpy as np


class Splitting:
    def __init__(self):
        pass

    def split_train_val_test(self, x, y, config):

        x = np.asarray(x)
        y = np.asarray(y)

        if len(x) != len(y):
            raise ValueError("X and y must have the same number of samples")

        if len(x) == 0:
            raise ValueError("Dataset cannot be empty")


        random_state = config.get('random_state', None)
        test_ratio = config.get('test_perc', 0.2)
        val_ratio = config.get('val_perc', 0.1)
        stratify = config.get('stratify', False)
        time_ordered = config.get("time_ordered", False)
        


        rng = np.random.default_rng(random_state)
        
        n_samples = len(x)

        test_size = int(n_samples * test_ratio)
        val_size =  int(n_samples * val_ratio)

        # bike_sharing
        if time_ordered:

            train_end = n_samples - test_size - val_size
            val_end = n_samples - test_size

            train_indices = np.arange(0, train_end)
            val_indices = np.arange(train_end, val_end)
            test_indices = np.arange(val_end, n_samples)

        else:

            # Stratified splitting (equal classes) 
            if stratify:

                if y.ndim == 2 and y.shape[1] > 1:
                    labels = np.argmax(y, axis=1)
                else:
                    labels = y.reshape(-1)

                train_indices = []
                val_indices = []
                test_indices = []

                for class_label in np.unique(labels):

                    class_indices = np.where(labels == class_label)[0]
                    class_indices = rng.permutation(class_indices)

                    class_test_size = int(len(class_indices) * test_ratio)
                    class_val_size = int(len(class_indices) * val_ratio)

                    test_indices.extend(
                        class_indices[:class_test_size]
                    )

                    val_indices.extend(
                        class_indices[
                            class_test_size:class_test_size + class_val_size
                        ]
                    )

                    train_indices.extend(
                        class_indices[class_test_size + class_val_size:]
                    )

                train_indices = rng.permutation(train_indices)
                val_indices = rng.permutation(val_indices)
                test_indices = rng.permutation(test_indices)

            # Normal random splitting
            else:

                indices = rng.permutation(n_samples)

                test_indices = indices[:test_size]

                val_indices = indices[
                test_size:test_size + val_size
                ]

                train_indices = indices[
                    test_size + val_size:
                ]

            # Apply indices
        x_train = x[train_indices]
        y_train = y[train_indices]

        x_val = x[val_indices]
        y_val = y[val_indices]

        x_test = x[test_indices]
        y_test = y[test_indices]

        return (
            x_train, y_train,
            x_val, y_val,
            x_test, y_test
        )


class Scaler:
    def fit(self, x):
        x = np.asarray(x, dtype= float)
        self.mean = np.mean(x, axis= 0)
        self.std = np.std(x, axis= 0)

        return self

    def transform(self, x):
        x = np.asarray(x, dtype= float)
        return (x - self.mean) / (self.std) 