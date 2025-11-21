import numpy as np
from src.layers import DenseLayer


class NeuralNetwork:
    def __init__(self):
        self.layer1 = DenseLayer(input_dim=2,n_units=3,activation="relu")
        
        #The chief
        self.layer2 = DenseLayer(input_dim=3,n_units=1,activation="sigmoid")
        
        
    def forward(self,X):
        
        A1 = self.layer1.forward(X)
        
        A2 = self.layer2.forward(A1)
        
        return A2
        
        
        
        
        