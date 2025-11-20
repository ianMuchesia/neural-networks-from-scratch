import numpy as np

class SingleNeuron:
    def __init__(self,input_dim):
        self.input_dim = input_dim
        
        #Create a column vector of shape (input_dim, 1)
        self.W = np.random.randn(input_dim,1) * 0.01
        
        #Bias is a scalar(0.0)
        self.b = 0.0
        
        
    def forward(self,X):
        # transpose to make sure the structure matches
        #print("1. The shape of randomized weight: ",self.W.shape)
        Z = np.dot(self.W.T ,X) + self.b
        
        #print("2. The shape after dot product is: ",Z.shape)
        
        # sigmoid function
        A =  1 / (1 + np.exp(-Z))
        #print("3.The probability is: ",A)
        
        return A
    
    def compute_cost(self,A,Y):
        
        m = Y.shape[1]
        
        eps = 1e-8
        
        J = -1/m * np.sum(Y * np.log(A + eps) + (1 - Y) * np.log(1 - A + eps))        
        
        return np.squeeze(J)
    
    
    def backward(self, X,A,Y):
        
        m = Y.shape[1]
        
        d_W = 1/m * np.dot(X ,(A-Y).T)
        
        d_b = 1/m * np.sum(A-Y)
        
        return d_W,d_b
        
    def update_params(self, dW,db, learning_rate):
        # Gradient descent update rule
        self.W = self.W  - learning_rate * dW
        self.b = self.b  - learning_rate * db        
        
       
        