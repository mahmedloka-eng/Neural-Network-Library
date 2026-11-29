#######################################################

import numpy as np

    
class Loss:

    @staticmethod
    def mse(a ,y):
        return np.mean((y - a)**2)
    
    @staticmethod
    def mse_backward(a ,y):
        dL_da = 2 * (a - y) / a.size
        return dL_da
    
    @staticmethod
    def b_cross_entropy(a, y):
        a = np.clip(a , 1e-7, 1 - 1e-7) #log pro
        return -np.mean(y * np.log(a) + (1 - y) * np.log(1 - a))
        
    @staticmethod
    def b_cross_entropy_backward(a, y):
        a = np.clip(a , 1e-7, 1 - 1e-7) #log pro
        dL_da = (a - y) / (a * (1 - a) * a.size)
        return dL_da

    @staticmethod
    def c_cross_entropy(a, y):
        a = np.clip(a, 1e-7, 1.0)
        return -np.mean(np.sum(y * np.log(a), axis=1))

    @staticmethod
    def c_cross_entropy_backward(a, y):
        a = np.clip(a, 1e-7, 1.0)
        return -y / (a * len(y))

