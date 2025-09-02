import nltk
nltk.download('stopwords')
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
lemmatizer = WordNetLemmatizer()
import json
import pickle

import numpy as np
import tensorflow as tf
from keras.models import Sequential
from keras.layers import Dense, Activation, Dropout
from tensorflow.keras.optimizers import Adam
import random

words=[]
classes = []
documents = []
ignore_words = list(set(stopwords.words('english')))
ignore_words.extend(['!', '#', '$', '%', '&', "'", "''"])
data_file = open('intents_v1.json').read()
intents = json.loads(data_file)


for intent in intents['intents']:
    for pattern in intent['patterns']:

        #tokenize each word
        w = nltk.word_tokenize(pattern)
        words.extend(w)
        #add documents in the corpus
        documents.append((w, intent['tag']))

        # add to our classes list
        if intent['tag'] not in classes:
            classes.append(intent['tag'])

    
# lemmatize, lower each word and remove duplicates
words = [lemmatizer.lemmatize(w.lower()) for w in words if w not in ignore_words]
words = sorted(list(set(words)))
# sort classes
classes = sorted(list(set(classes)))
# documents = combination between patterns and intents
print (len(documents), "documents")
# classes = intents
print (len(classes), "classes", classes)
# words = all words, vocabulary
print (len(words), "unique lemmatized words", words)

pickle.dump(words,open('words.pkl','wb'))
pickle.dump(classes,open('classes.pkl','wb'))


# create our training data
training = []
# create an empty array for our output
output_empty = [0] * len(classes)
# training set, bag of words for each sentence
for doc in documents:
    # initialize our bag of words
    bag = []
    # list of tokenized words for the pattern
    pattern_words = doc[0]
    # lemmatize each word - create base word, in attempt to represent related words
    pattern_words = [lemmatizer.lemmatize(word.lower()) for word in pattern_words]
    # create our bag of words array with 1, if word match found in current pattern
    for w in words:
        bag.append(1) if w in pattern_words else bag.append(0)
    
    # output is a '0' for each tag and '1' for current tag (for each pattern)
    output_row = list(output_empty)
    output_row[classes.index(doc[1])] = 1
    
    training.append([bag, output_row])
# shuffle our features and turn into np.array
random.shuffle(training)
training = np.array(training, dtype = object)
# create train and test lists. X - patterns, Y - intents
train_x = list(training[:,0])
train_y = list(training[:,1])
print("Training data created")


# Create model - 3 layers. First layer 128 neurons, second layer 64 neurons and 3rd output layer contains number of neurons
# equal to number of intents to predict output intent with softmax
model = Sequential()
model.add(Dense(64, input_shape=(len(train_x[0]),), activation='relu'))
model.add(Dropout(0.3))
model.add(Dense(32, activation='relu'))
model.add(Dropout(0.3))
model.add(Dense(len(train_y[0]), activation='softmax'))

# Compile model. Stochastic gradient descent with Nesterov accelerated gradient gives good results for this model
optimizer = Adam(learning_rate=0.001, amsgrad=True)
model.compile(loss='categorical_crossentropy', optimizer=optimizer, metrics=['accuracy'])

#fitting and saving the model 
from tensorflow.keras.callbacks import EarlyStopping
early_stopping = EarlyStopping(monitor='loss', patience=5)
hist = model.fit(np.array(train_x), np.array(train_y), epochs=75, batch_size=16, verbose=1, callbacks=[early_stopping])

converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

with open('chatbot_new_model.tflite', 'wb') as f:
    f.write(tflite_model)

print("model created")



# new keras model updated
# import nltk
# nltk.download('stopwords')
# from nltk.corpus import stopwords
# from nltk.stem import WordNetLemmatizer
# lemmatizer = WordNetLemmatizer()
# import json
# import pickle

# import numpy as np
# from keras.models import Sequential
# from keras.layers import Dense, Dropout
# from tensorflow.keras.optimizers import Adam
# import random

# # -------------------------------------------------------
# # Data Preparation
# # -------------------------------------------------------
# words = []
# classes = []
# documents = []
# ignore_words = list(set(stopwords.words('english')))
# ignore_words.extend(['!', '#', '$', '%', '&', "'", "''"])
# data_file = open('intents_v1.json').read()
# intents = json.loads(data_file)

# for intent in intents['intents']:
#     for pattern in intent['patterns']:
#         # Tokenize each word
#         w = nltk.word_tokenize(pattern)
#         words.extend(w)
#         # Add documents in the corpus
#         documents.append((w, intent['tag']))

#         # Add to our classes list
#         if intent['tag'] not in classes:
#             classes.append(intent['tag'])

# # Lemmatize, lowercase, and remove duplicates
# words = [lemmatizer.lemmatize(w.lower()) for w in words if w not in ignore_words]
# words = sorted(list(set(words)))
# classes = sorted(list(set(classes)))

# print(len(documents), "documents")
# print(len(classes), "classes", classes)
# print(len(words), "unique lemmatized words", words)

# # Save words and classes for later use
# pickle.dump(words, open('words.pkl', 'wb'))
# pickle.dump(classes, open('classes.pkl', 'wb'))

# # -------------------------------------------------------
# # Training Data
# # -------------------------------------------------------
# training = []
# output_empty = [0] * len(classes)

# for doc in documents:
#     bag = []
#     pattern_words = doc[0]
#     pattern_words = [lemmatizer.lemmatize(word.lower()) for word in pattern_words]
#     for w in words:
#         bag.append(1 if w in pattern_words else 0)

#     output_row = list(output_empty)
#     output_row[classes.index(doc[1])] = 1
#     training.append([bag, output_row])

# random.shuffle(training)
# training = np.array(training, dtype=object)

# train_x = list(training[:, 0])
# train_y = list(training[:, 1])

# print("Training data created")

# # -------------------------------------------------------
# # Model Creation
# # -------------------------------------------------------
# model = Sequential()
# model.add(Dense(64, input_shape=(len(train_x[0]),), activation='relu'))
# model.add(Dropout(0.3))
# model.add(Dense(32, activation='relu'))
# model.add(Dropout(0.3))
# model.add(Dense(len(train_y[0]), activation='softmax'))

# optimizer = Adam(learning_rate=0.001, amsgrad=True)
# model.compile(loss='categorical_crossentropy', optimizer=optimizer, metrics=['accuracy'])

# from tensorflow.keras.callbacks import EarlyStopping
# early_stopping = EarlyStopping(monitor='loss', patience=5)

# hist = model.fit(np.array(train_x), np.array(train_y),
#                  epochs=75, batch_size=16, verbose=1,
#                  callbacks=[early_stopping])

# # -------------------------------------------------------
# # Save the Keras Model
# # -------------------------------------------------------
# model.save("chatbot_model.h5")
# print("Keras model saved as chatbot_model.h5")
