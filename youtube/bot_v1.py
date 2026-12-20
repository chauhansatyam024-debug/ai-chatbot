import numpy as np
import random
import nltk
import json
from tensorflow.keras.models import load_model
from nltk.stem import WordNetLemmatizer
with open('intents.json') as file:
    data = json.load(file)

model = load_model("model.h5")

lemi = WordNetLemmatizer()
words = []
labels =[]
for intent in data['intents']:
    for pattern in intent['patterns']:
        tokens = nltk.word_tokenize(pattern.lower())
        words.extend(tokens)
    labels.append(intent['tag'])

words = [lemi.lemmatize(w) for w in words]
words = sorted(set(words))
labels = sorted(set(labels))


#convert user input to Bag of words

def preprocess(sentence):
    tokens = nltk.word_tokenize(sentence.lower())
    tokens = [lemi.lemmatize(w) for w in tokens]
    return [1 if w in tokens else 0 for w in words]


while True:
    user_input = input("you: ")
    if user_input.lower() == 'quit':
        break
    bow = np.array(preprocess(user_input))
    prediction = model.predict(np.array([bow]))[0] # it return multiple array so we take 0 lst
    pre_intent = labels[np.argmax(prediction)] # return index of biggest value

    for intent in data['intents']:
        if intent['tag'] == pre_intent:
            print("bot: ",random.choice(intent["responses"]))