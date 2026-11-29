import numpy as np

class Activations :

    act_group = {
        "linear" : (lambda z : z , lambda z,a : 1.0),
        # "sigmoid" : (lambda z : 1 /(1 + np.exp(-z)) ,lambda z ,a : a * [1 - a]),
        "sigmoid" : (lambda z : 1 /(1 + np.exp(-z)) ,lambda z ,a : np.asanyarray(a) * (1 - np.asanyarray(a))),
        "relu" : (lambda z : np.maximum(0,z) , lambda z, a : np.where(z > 0, 1, 0) ),
        "tanh" : (np.tanh , lambda z, a : 1 - a**2 ),
        "softmax" : (lambda z : (lambda exp_z : exp_z / np.sum(exp_z, axis= 1, keepdims= True))(np.exp(z - np.max(z, axis= 1, keepdims= True))), None)

    }

    # refer
    # def softmax(z):
    #     #stability
    #     z = z - np.max(z, axis=1, keepdims=True)  
    #     e = np.exp(z)
    #     return e / np.sum(e, axis=1, keepdims=True)


    def __init__(self, name: str):
        if name not in self.act_group:
            raise ValueError(f"Unknown activation {name}.")
        
        self.name = name 
        self._forward, self._backward = self.act_group[name]

    def forward(self,z) :
        return self._forward(z)

    def backward(self, z, a):
        return self._backward(z, a)

    def __call__(self, z):
        # Allows the instance to be called like a function
        return self.forward(z)

        