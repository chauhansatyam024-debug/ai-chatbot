import numpy as np
import json
import nltk
from nltk.stem import WordNetLemmatizer
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense,Dropout
from sklearn.preprocessing import LabelBinarizer

#nlp setup

#nltk.download('punkt')   already done
#nltk.download('punkt_tab')
#nltk.download('wordnet')

lemi = WordNetLemmatizer()

#load data
with open("intents.json") as file:
    data = json.load(file)
#prepare training data
#we're preparing sentences with their intent

words =[]
labels =[]
documents = []

for intent in data['intents']:
    for pattern in intent['patterns']:
        tokens = nltk.word_tokenize(pattern.lower())
        words.extend(tokens)
        documents.append((tokens,intent['tag']))
    labels.append(intent['tag'])

#clean vocabulaory

words = [lemi.lemmatize(w) for w in words]
words = sorted(set(words))
labels = sorted(set(labels))

#bag of words

training = []
output = []

encoder = LabelBinarizer()
output_labels = encoder.fit_transform(labels)
label_map = dict(zip(labels,output_labels))

for tokens,tag in documents:
    sente = [lemi.lemmatize(w) for w in tokens]
    bag = [1 if w in sente else 0 for w in words]
    training.append(bag)
    output.append(label_map[tag])

#building nn
#input -> pattern detection
#dropout -> avoids memorization
#softmax -> probability

model = Sequential()
model.add(Dense(128,activation='relu',input_shape=(len(words),))) # e.g -> (155,) a tuple with one item meaning a vector of 155 numbers
model.add(Dropout(0.5))
model.add(Dense(64,activation='relu'))
model.add(Dropout(0.5))
model.add(Dense(len(labels),activation='softmax'))

#train and save the model

model.compile(
    loss ='categorical_crossentropy', # it's kind of classification problem
    optimizer ='adam', # to make the training faster
    metrics =['accuracy']
)

#storing and organizing large,complex datasets and models efficentiely with architecture ,weight val

model.fit(np.array(training),np.array(output),epochs=200,batch_size=8)
model.save("model.h5")





