import json
import pickle
import random
import nltk
from nltk.stem import WordNetLemmatizer

lemy = WordNetLemmatizer()

with open("chatbot_model.pkl","rb") as file:
    model = pickle.load(file)

with open("label_encoder.pkl","rb") as file:
    label_encoder =  pickle.load(file)


with open("intents.json" ,"r") as file:
    data = json.load(file)

while True:
    text = input("you : ").lower()
    if text == 'quit':
        break
    tokens = nltk.word_tokenize(text)
    tokens = [lemy.lemmatize(w) for w in tokens]
    text = " ".join(tokens)

    number = model.predict([text])[0]
    tag = label_encoder.inverse_transform([number])[0]

    for intent in data['intents']:
        if intent['tag'] == tag:
            print("Bot : " ,random.choice(intent['responses']))