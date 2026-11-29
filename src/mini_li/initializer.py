import numpy as np
# np.random.seed(42)


class Initializer:
    @staticmethod
    def random(n_input, n_neurons, scale = 0.1):
        w = np.random.randn(n_input, n_neurons) * scale
        return w
    
    # for S functions(sigmoid, Tanh) 
    @staticmethod
    def xavier(n_input, n_neurons):
        scale = np.sqrt(2.0 / (n_input + n_neurons))
        w = np.random.randn(n_input, n_neurons) * scale
        return w
    # this is for relu 
    @staticmethod
    def he(n_input, n_neurons):
        scale = np.sqrt(2.0 / n_input)
        w = np.random.randn(n_input, n_neurons) * scale
        return w
    
    @staticmethod
    def layer_init(n_input, n_neurons, activation):
        if activation == "relu":
            return Initializer.he(n_input, n_neurons)
        else:
            return Initializer.xavier(n_input, n_neurons)

    