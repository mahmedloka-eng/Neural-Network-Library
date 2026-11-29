import numpy as np
from .layer import Layer
from .optimizer import *

class Mlp:
    def __init__(self, layer_size, activation, lr =0.01, dropout_rate = None, r_lambda = 0.1, optimizer_name = None, regularization = None):
        self.layer_size = layer_size
        self.activation = activation
        self.r_lambda = r_lambda
        self.regularization = regularization
        self.dropout_rate = dropout_rate if dropout_rate is not None else 0.0
        
      
        self.layers = []

        for i in range(len(self.layer_size) - 1):
            last_lay = (i ==len(self.layer_size) - 2)
            rate = 0.0 if last_lay else self.dropout_rate

            layer = Layer(
                self.layer_size[i],
                self.layer_size[i+1],
                self.activation[i],
                self.r_lambda,
                self.regularization,
                # self.dropout_rate,
                rate
            )

            self.layers.append(layer)

        if optimizer_name is None:
        # setting adam as the default optimizer
            optimizer_name = Adam
        
        self.optimizer = optimizer_name(self.params(), lr)
        

    def forward(self, x, training =True):
        self.x = x
        current_output = x

        for layer in self.layers:
            current_output = layer.forward(current_output, training = training )

        return current_output
        

    def backward(self , dL_doutput):
        current_grad = dL_doutput

        for layer in reversed(self.layers):
            current_grad = layer.backward(current_grad)

        return current_grad

    def params(self):
        for layer in self.layers:
            yield from layer.params()


    def zero_grad(self):
        self.optimizer.zero_grad()

    def update(self):
        self.optimizer.update()


