import numpy as np


#layers using detective logic

#Shape (n_units, input_dim)

#The "Detectives" (rows) looking at "Features" (columns)


class DenseLayer:
    def __init__(self, input_dim,n_units,activation="relu"):
        self.input_dim = input_dim
        self.n_units = n_units
        self.activation = activation
        
        #gives detectives a random starting preferecnes, (yes,no)
        self.W = np.random.randn(n_units,input_dim) * 0.01
        
        
        #We usually initialize biases to zero,we want to start 
        # neutral, and let wwight do the tocking
        self.b = np.zeros((n_units,1))
        
    def forward(self,X):
        self.X = X
        
        
        Z = self.W @ self.X + self.b
        
        self.Z = Z
        
        A = np.maximum(0,self.Z)
        
        self.A = A
        
        
        if(self.activation == "relu"):
            self.A = np.maximum(0,self.Z)
        elif self.activation == "sigmoid":
            self.A = 1/(1 + np.exp(-self.Z))
        
        
        return self.A
        
                