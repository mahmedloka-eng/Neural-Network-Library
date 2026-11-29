import numpy as np
from .layer import Layer


class Optimizer:
    def __init__(self, params, lr= 0.01, ):
        self.params = list(params)
        self.lr = lr

    def zero_grad(self):
        for p in self.params:
            p.grad[...] = 0

    def update(self):
        # if you called base update()
        raise NotImplementedError

class SGD(Optimizer):
    def update(self):
        for p in self.params:
            p.data -= self.lr * p.grad


class Momentum(Optimizer):
    def __init__(self, params, lr, beta1 = 0.9):
        super().__init__(params, lr)
        self.beta1 = beta1
        self.v = [np.zeros_like(p.data) for p in self.params]

    def update(self):
        for i, p in enumerate(self.params):
            self.v[i] = self.beta1 * self.v[i] - self.lr * p.grad
            p.data += self.v[i]

class Adam(Optimizer):
    def __init__(self, params, lr= 0.01, beta1 = 0.9, beta2 =0.999,eps= 1e-8):
        super().__init__(params, lr)
        self.beta1 = beta1 
        self.beta2 = beta2
        self.eps = eps
        self.v = [np.zeros_like(p.data) for p in self.params]
        self.s = [np.zeros_like(p.data) for p in self.params]   
        self.t = 0


    def update(self):
        self.t += 1
        for i, p in enumerate(self.params):
            self.v[i] = self.beta1 * self.v[i] + (1 - self.beta1) * p.grad 
            self.s[i] = self.beta2 * self.s[i] + (1 - self.beta2) * p.grad ** 2


            v_corrected = self.v[i] / (1 - self.beta1 ** self.t)
            s_corrected = self.s[i] / (1 - self.beta2 ** self.t)

            p.data -= self.lr * v_corrected / (np.sqrt(s_corrected) + self.eps)


