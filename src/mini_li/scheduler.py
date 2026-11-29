import numpy as np

class LRScheduler:
    """Learning rate scheduling strategies"""
    
    @staticmethod
    def constant(initial_lr, epoch, **kwargs):

        return initial_lr
    
    @staticmethod
    def step_decay(initial_lr, epoch, step_size=30, gamma=0.1, **kwargs):

        return initial_lr * (gamma ** (epoch // step_size))
    
    @staticmethod
    def exponential_decay(initial_lr, epoch, decay_rate=0.01, **kwargs):

        return initial_lr * np.exp(-decay_rate * epoch)
    
    @staticmethod
    def cosine_annealing(initial_lr, epoch, total_epochs=30, **kwargs):

        return initial_lr * 0.5 * (1 + np.cos(np.pi * epoch / total_epochs))
    