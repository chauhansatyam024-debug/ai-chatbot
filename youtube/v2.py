# tf-idf version
#smart customer support chatbot using tf-idf & logistic regression

#bag of words doesn't give importance to words , but tf-idf gives
#no neural network

import json
import nltk
from nltk.stem import WordNetLemmatizer as wnl
from sklearn.feature_extraction.text import TfidfVectorizer as tfidf # text into important numerical values
from sklearn.linear_model import LogisticRegression as lrg
from sklearn.pipeline import Pipeline #combine multiple steps into a clean workflow
from sklearn.preprocessing import LabelEncoder as lend
import pickle # save & load the model for reuse


#already donwloaded nlp resources during v1 project

lemy = wnl() #lemmatizer

with open("intents.json") as file:
    data = json.load(file)

sentences = [] # input , what the user says
labels = [] # what it means , output

for intent in data['intents']:
    for pattern in intent['patterns']:
        tokens = nltk.word_tokenize(pattern.lower())
        tokens = [lemy.lemmatize(w) for w in tokens ]
        sentences.append(" ".join(tokens)) #tfidf expect each sentence as one string,not a lsit of words
        labels.append(intent['tag'])

#encode label
len = lend()
encoded = len.fit_transform(labels)
# print(len.classes_)
# print(labels)
# print(encoded)

#

tfidf = tfidf()

x = tfidf.fit_transform(sentences)
#print(sentences)
#print(tfidf.get_feature_names_out())
#print(x.toarray()) to see the exact converted number after tf-idf ,each row is one sentence ,each  column  is one word

#vector = tfidf.transform([sentences])
#print(vector.toarray())

#create ml pipeline - chains steps together cleanly
model = Pipeline([
    ('tfidf',tfidf), # coz tfidf = tfidf() , so that's why we don't hv to write ()
    ('clsf',lrg())
])

#train model

model.fit(sentences,encoded) #learns relationship between words and intent

# save model and label encoder

with open("chatbot_model.pkl" ,"wb") as file : # "wb" means write binary. It's the mode argument of open(), and you need it for saving .pkl files because pickle writes bytes, not text.
    pickle.dump(model,file) #dumping it keeps it on disk

with open("label_encoder.pkl" ,"wb") as file:
    pickle.dump(encoded,file)













