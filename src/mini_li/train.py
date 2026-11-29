import numpy as np
from mini_li.losses import Loss
from mini_li.scheduler import LRScheduler
from mini_li.one import one_hot
from .metrics import *
import logging
logger = logging.getLogger(__name__)


Losses = {
    "mse":(Loss.mse, Loss.mse_backward),
    "bce":(Loss.b_cross_entropy, Loss.b_cross_entropy_backward),
    "cce":(Loss.c_cross_entropy, Loss.c_cross_entropy_backward)
 }


class Training:
    def __init__(self, model, loss_n ="mse", batch_size = 32, epochs = 50, scheduler = None, scheduler_kwargs = None):
        self.model = model
        self.loss_n = loss_n
        self.loss_fo, self.loss_bcw = Losses[loss_n]
        self.batch_size = batch_size
        self.epochs = epochs
        self.initial_lr = self.model.optimizer.lr
        self.scheduler = scheduler
        self.is_classification = loss_n in ("bce", "cce") #acc
        self.scheduler_kwargs = scheduler_kwargs or {}
        self.train_loss_history = []
        self.val_loss_history = []
        self.lr_history = []
        self.train_acc_history = []
        self.val_acc_history = []


    def get_lr(self, epoch):
        if self.scheduler is None:
            return self.initial_lr
        return self.scheduler(self.initial_lr, epoch, **self.scheduler_kwargs)
    

    def reg_lo(self, m):
        total = 0.0
        for layer in self.model.layers:
            if layer.regularization == "L2":  
                total += layer.r_lambda * np.sum(layer.w.data ** 2) / (2 * m)
            elif layer.regularization == "L1":
                total += layer.r_lambda * np.sum(np.abs(layer.w.data)) / m
        
        return total
    
    #  this is for preparing the y 
    def prepare_y(self, y):
        output_dim = self.model.layer_size[-1]

        if self.loss_n == "cce" and np.ndim(y) == 1:
            return one_hot(np.asarray(y).astype(int), output_dim)

        y = np.array(y, dtype =float)

        if self.loss_n in ("mse","bce"):

            if y.ndim == 1:
                if output_dim == 1:
                    y = y.reshape(-1, 1)
                else:
                    raise ValueError("y has wrong shape")

            if y.ndim != 2:
                raise ValueError("y has more than 2 dimensions ")

            if y.shape[1] != output_dim:
                raise ValueError("the y and the output dimensions aren't the same")

        return y

            
            
    def train(self, x_train, y_train, x_val, y_val):
        x_train = np.asarray(x_train, dtype = float)
        y_train = self.prepare_y(y_train)
        
        n_samp = x_train.shape[0]
        self.n_train = n_samp # reg 'n'
        for layer in self.model.layers:
            layer.n_train = n_samp
    
        for epoch in range(self.epochs):
            total_loss = 0.0

            self.model.optimizer.lr = self.get_lr(epoch)

            shuff = np.random.permutation(n_samp)

            x_shuffled = x_train[shuff]
            y_shuffled = y_train[shuff]

            for start in range(0, n_samp , self.batch_size):

                x_batch = x_shuffled[start:start + self.batch_size] 
                y_batch = y_shuffled[start:start + self.batch_size]

                a = self.model.forward(x_batch, training = True)
                # h_loss = self.loss_fo(a , y_batch)
                loss_da = self.loss_fo(a , y_batch)
                self.model.zero_grad()
                loss_grad = self.loss_bcw(a, y_batch)
                self.model.backward(loss_grad)
                self.model.update()

                total_loss += loss_da * len(x_batch)

            epoch_loss = total_loss / n_samp

            self.train_loss_history.append(epoch_loss)
            self.lr_history.append(self.model.optimizer.lr)
            if self.is_classification:
                a_train = self.model.forward(x_train, training= False)
                self.train_acc_history.append(self.accuracy(a_train, y_train))


            if x_val is not None:
                m = self.evaluate(x_val, y_val)
                self.val_loss_history.append(m["loss"])
                if "accuracy" in m:
                    self.val_acc_history.append(m["accuracy"])
            
            msg = f"epoch {epoch + 1}/{self.epochs} | loss {epoch_loss:.4f}"
            if self.train_acc_history:
                msg += f" | acc {self.train_acc_history[-1]:.2f}"
            if self.val_loss_history:
                msg += f" | val_loss {self.val_loss_history[-1]:.4f}"
            if self.val_acc_history:
                msg += f" | val_acc {self.val_acc_history[-1]:.2f}"
            logger.info(msg)

    def accuracy(self, a, y_true):
        if y_true.shape[1] == 1:
            predictoins = (a >= 0.5).astype(int)
            labels = y_true.astype(int)
        else:
            predictoins = np.argmax(a, axis=1)
            labels = np.argmax(y_true, axis=1)
            
        return np.mean(predictoins == labels) * 100

    def predict_proba(self, x):
        x = np.asarray(x, dtype= float)
        a = self.model.forward(x, training= False)
        return a

    def predict(self, x):
        pr = self.predict_proba(x)
        if self.loss_n == "mse":
            return pr
        if pr.shape[1] == 1:
            return (pr >= 0.5).astype(int)
        return np.argmax(pr, axis= 1)
        
    # for test,validate
    def evaluate(self, x, y, beta= 1.0):
        x = np.asarray(x, dtype =float)
        y = self.prepare_y(y)
        
        a = self.model.forward(x, training = False) 
        loss = self.loss_fo(a, y)

        metrics = {"loss": loss}

        if self.is_classification:
            # binary
            if y.shape[1] == 1:
                y_pred = (a >= 0.5).astype(int)
                y_true = y.astype(int)
                n_classes = 2
            else:
                # multi_class
                y_pred = np.argmax(a, axis= 1)
                y_true = np.argmax(y, axis= 1)
                n_classes = y.shape[1]

            rep = classification_report(y_true, y_pred, n_classes, beta)
            metrics["accuracy"] = np.mean(np.ravel(y_pred) == np.ravel(y_true)) * 100
            metrics["confusion_matrix"] = confusion_matrix(y_true, y_pred, n_classes)
            metrics.update(rep)
        else:
            metrics["mse"] = loss
            metrics["r2"] = r2(y, a)

        return metrics
