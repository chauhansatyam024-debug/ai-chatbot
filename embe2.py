import torch
import numpy as np
import json
import torch.nn as nn
from gensim.models import KeyedVectors
model = KeyedVectors.load("glove_50.model") # gensim vector
with open("intents.json" ,"r") as f:
    data  = json.load(f)



def sentence_to_vector(sentence,model):
    sentence = sentence.lower().split()
    vectors = [model[w] for w in sentence if w in model]


    """ it will return vector of word in sentence , e.g : hello there ,
    so it will give vector of hello and there , two vector from model taken from gensim"""

    if not vectors:
        return np.zeros(50)

    #this is if user enter something gibberish or nothing , so our model doesn't crash

    return np.mean(vectors,axis=0)

class IntentClassifier(nn.Module):
    def __init__(self,input_size,hidden_size,num_classes):
        super().__init__() # required to call nn.module , that is important for neural network

        self.network = nn.Sequential(
            nn.Linear(input_size,hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size,num_classes)
        )
    def forward(self,x):
        return self.network(x)


x = []
y = []

for intent in data['intents']:
    if intent['tag'] == 'fallback':
        continue

    for pattern in intent['patterns']:

        vector = sentence_to_vector(pattern,model)
        x.append(vector)
        y.append(intent['tag'])

tags = sorted(set(y))
tag_to_index = {tag : i for i , tag in enumerate(tags)}
y_indices = [tag_to_index[tag] for tag in y]

print("training examples",len(x))
print('intent classes',len(tags))
print('first vector length',len(x[0]))
print('first label',y[0],'->',y_indices[0])

x_tensor = torch.tensor(np.array(x),dtype=torch.float32)
y_tensor = torch.tensor(y_indices,dtype= torch.long)

print('x shape:',x_tensor.shape)
print('y shape : ',y_tensor.shape)

        
