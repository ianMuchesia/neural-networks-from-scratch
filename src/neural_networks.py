import numpy as np



#our neurons
INPUT_SIZE = 784
HIDDEN_SIZE = 64
OUTPUT_SIZE = 10



#weight at the start
W = np.random.randn(INPUT_SIZE,HIDDEN_SIZE)


#bias
b = np.zeros((HIDDEN_SIZE))


#weight at level 2
W2 = np.random.randn(HIDDEN_SIZE,OUTPUT_SIZE)


#bias at level 2
b2 = np.zeros((OUTPUT_SIZE))



#our number of images in batch
NUM_OF_IMAGES = 12

X = np.random.randn(NUM_OF_IMAGES,INPUT_SIZE)

print(X.shape)

Z1 = np.dot(X,W) + b

print(Z1.shape)


H1 = np.maximum(0,Z1)

print(H1.shape)


Z2  = np.dot(H1,W2) + b2

print(Z2.shape)


#softmax
Z2  = Z2 - np.max(Z2,axis=1,keepdims=True)
Z2 = np.exp(Z2)
Z2 = Z2 / np.sum(Z2,axis=1,keepdims=True)

print(Z2.shape)



#probability matrix

#tiny number to prevent crashes
eps = 1e-12
prob_matrix = np.log(Z2 + eps)

print(prob_matrix.shape)


Y = [0,0,0,0,0,1,0,0,0,0]


L = -1/NUM_OF_IMAGES * np.sum(Y * prob_matrix)

print(Y * prob_matrix) 





##Neural network class
class NeuralNetwork:
    def __init__(self,input_size, hidden_size, output_size):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        
        self.W = np.random.randn(input_size,hidden_size)
        self.b = np.zeros((hidden_size))
        
        self.W2 = np.random.randn(hidden_size,output_size)
        self.b2 = np.zeros((output_size))
        
        
    def Relu(self,Z):
        H = np.maximum(0,Z)
    
        return H
    
    
    def softmax(self,Z):
        Z =Z -np.max(Z,axis=1,keepdims=True)
        Z = np.exp(Z)
        Z = Z / np.sum(Z,axis=1,keepdims=True)
        
        return Z
        
        
    def forward(self,X):
        #1. Hidden Layer LInear part Z1
        Z1 = np.dot(X,self.W) + self.b
        print("The shape of Z1 is equals to ",Z1.shape)
        
        
        #2. Hidden layer activation
        H1 = self.Relu(Z1)
        print("The shape after relu part 1: ",H1)
        
        
        #3. Output Layer Linear Part(Z2)
        Z2 = np.dot(H1,self.W2) + self.b2
        print("The shape of Z2 is equals to ",Z2.shape)
        
        
        #4. Output Layer Activation (p)
        P = self.softmax(Z2)
        print("The shape of Probability after softmax is equals to  ",P.shape)
        
        
        return P
        
        
        
        
        



        



