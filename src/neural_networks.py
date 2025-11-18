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



