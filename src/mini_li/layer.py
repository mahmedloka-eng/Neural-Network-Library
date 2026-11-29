import numpy as np


from mini_li.initializer import Initializer
from mini_li.activations import Activations
# from .losses import Loss


class Param:
    def __init__(self, data):
        self.data = data
        self.grad = np.zeros_like(data)

class Layer:
    def __init__(self, n_input, n_neuerons, activation = "relu" ,
                  r_lambda = 0.01 , regularization = None, dropout_rate = 0.0):
        self.w = Param(Initializer.layer_init(n_input, n_neuerons, activation))
        self.b = Param(np.zeros((1 ,n_neuerons)))
        self.r_lambda = r_lambda
        self.regularization = regularization
        self.act_fun = Activations(activation)
        self.dropout_rate = dropout_rate
        self.n_train = None

        # we do not need the dorpout in test and en
    def forward(self, x, training= False):
        self.x = x #for backward
        self.z = x @ self.w.data + self.b.data

        '''
        act_fun = Activations.act_group[self.activation]
        self.a  = act_fun(self.z)
        '''
        #  a_predrop for activation_fun like sigmoid
        self.a_predrop = self.act_fun.forward(self.z)

        if training and self.dropout_rate > 0.0:
            keep = 1.0 - self.dropout_rate
            self.mask = (np.random.rand(*self.a_predrop.shape) < keep) / keep
            self.a = self.a_predrop * self.mask
        else:
            self.mask = None
            self.a = self.a_predrop

        return self.a


    def backward(self ,dL_da):
        m = self.x.shape[0]
        if self.mask is not None:
            dL_da = dL_da * self.mask

        '''
        _ , act_der = Activations.act_group[self.activation] 
        da_dz = act_der(self.z , self.a)
        
        '''
        # or
        # softmax sum 
        if self.act_fun.name == "softmax":
            dL_dz = self.a_predrop * (
                dL_da - np.sum(dL_da * self.a_predrop,
                  axis= 1,
                  keepdims= True )
                )
        else:
            da_dz= self.act_fun.backward(self.z, self.a_predrop)
            dL_dz = dL_da * da_dz
        
        dL_dw = self.x.T @ dL_dz
        dL_db = np.sum(dL_dz, axis=0,keepdims=True)
        dL_dx = dL_dz @ self.w.data.T


        n =  self.n_train if self.n_train else m

        if self.regularization == "L2":
            dL_dw += (self.r_lambda / n) * self.w.data
        elif self.regularization == "L1":
            dL_dw +=  (self.r_lambda / n) * np.sign(self.w.data)

        self.w.grad += dL_dw
        self.b.grad += dL_db

        return dL_dx
    
    def params(self):
        return [self.w, self.b]





    
    