# import nltk
# import numpy as np
# import tensorflow as tf
# import json
# import random
# import pickle
# from nltk.stem import WordNetLemmatizer
# import tkinter
# from tkinter import *

# # Load TensorFlow Lite Model
# interpreter = tf.lite.Interpreter(model_path="chatbot_new_model.tflite")
# interpreter.allocate_tensors()

# # Get model input/output details
# input_details = interpreter.get_input_details()
# output_details = interpreter.get_output_details()

# # Load required data
# words = pickle.load(open('words.pkl', 'rb'))
# classes = pickle.load(open('classes.pkl', 'rb'))
# intents = json.loads(open('intents_v1.json').read())

# lemmatizer = WordNetLemmatizer()

# # Function to preprocess input sentence
# def clean_up_sentence(sentence):
#     sentence_words = nltk.word_tokenize(sentence)
#     sentence_words = [lemmatizer.lemmatize(word.lower()) for word in sentence_words]
#     return sentence_words

# # Function to convert sentence into bag of words
# def bow(sentence):
#     sentence_words = clean_up_sentence(sentence)
#     bag = [0] * len(words)
#     for s in sentence_words:
#         for i, w in enumerate(words):
#             if w == s:
#                 bag[i] = 1
#     return np.array([bag], dtype=np.float32)

# # Function to predict intent using TensorFlow Lite Model
# def predict_class(sentence):
#     input_data = bow(sentence)

#     # Set input tensor
#     interpreter.set_tensor(input_details[0]['index'], input_data)

#     # Run inference
#     interpreter.invoke()

#     # Get output tensor
#     output_data = interpreter.get_tensor(output_details[0]['index'])

#     # Process results
#     ERROR_THRESHOLD = 0.25
#     results = [[i, r] for i, r in enumerate(output_data[0]) if r > ERROR_THRESHOLD]
#     results.sort(key=lambda x: x[1], reverse=True)

#     return [{"intent": classes[r[0]], "probability": str(r[1])} for r in results]

# # Function to get response based on predicted intent
# def getResponse(ints):
#     if not ints:
#         return "Sorry, I didn't understand that."
    
#     tag = ints[0]['intent']
#     for i in intents['intents']:
#         if i['tag'] == tag:
#             return random.choice(i['responses'])
    
#     return "Sorry, I didn't understand that."

# # Function to handle chatbot response
# def chatbot_response(text):
#     ints = predict_class(text)
#     return getResponse(ints)

# # GUI using Tkinter
# BG_GRAY = "#ABB2B9"
# BG_COLOR = "#c5f0e3"
# TEXT_COLOR = "#000000"
# FONT = "Helvetica 14"
# FONT_BOLD = "Helvetica 13 bold"

# def send(event):
#     msg = EntryBox.get("1.0", 'end-1c').strip()
#     EntryBox.delete("0.0", END)
#     if msg != '':
#         ChatLog.config(state=NORMAL)
#         ChatLog.insert(END, "You: " + msg + '\n\n')
#         ChatLog.config(foreground=TEXT_COLOR, font=("Verdana", 12))

#         res = chatbot_response(msg)
#         ChatLog.insert(END, "Bot: " + res + '\n\n')

#         ChatLog.config(state=DISABLED)
#         ChatLog.yview(END)

# # Create main window
# base = Tk()
# base.title("E-Commerce Chatbot")
# base.resizable(width=False, height=False)
# base.configure(width=600, height=600, bg=BG_COLOR)

# # Header
# head_label = Label(base, bg=BG_COLOR, fg=TEXT_COLOR, text="Welcome to E-Commerce Chatbot", font=FONT_BOLD, pady=10)
# head_label.place(relwidth=1)

# # Chat window
# ChatLog = Text(base, bd=0, bg=BG_COLOR, fg=TEXT_COLOR, font=FONT_BOLD)
# ChatLog.config(state=DISABLED)

# # Scrollbar
# scrollbar = Scrollbar(base, command=ChatLog.yview, cursor="heart")
# ChatLog['yscrollcommand'] = scrollbar.set

# # Entry box
# EntryBox = Text(base, bg="white", width="29", height="5", font="Arial", background="#dddddd")
# EntryBox.bind("<Return>", send)

# # Send button
# SendButton = Button(base, font=("Verdana", 12, 'bold'), text="Send", width="12", height=15,
#                     bd=0, bg="#ed9061", activebackground="#3c9d9b", fg='#ffffff',
#                     command=lambda: send(None))

# # Layout Adjustments
# scrollbar.place(x=575, y=6, height=600)
# ChatLog.place(x=5, y=40, height=500, width=570)
# EntryBox.place(x=0, y=540, height=60, width=450)
# SendButton.place(x=450, y=540, height=60, width=125)

# base.mainloop()





# #keras updated
# # import nltk
# # import numpy as np
# # import tensorflow as tf
# # import json
# # import random
# # import pickle
# # from nltk.stem import WordNetLemmatizer
# # from tensorflow.keras.models import load_model
# # import tkinter
# # from tkinter import *

# # # Load Keras Model
# # model = load_model("chatbot_model.h5")

# # # Load required data
# # words = pickle.load(open('words.pkl', 'rb'))
# # classes = pickle.load(open('classes.pkl', 'rb'))
# # intents = json.loads(open('intents_v1.json').read())

# # lemmatizer = WordNetLemmatizer()

# # # Function to preprocess input sentence
# # def clean_up_sentence(sentence):
# #     sentence_words = nltk.word_tokenize(sentence)
# #     sentence_words = [lemmatizer.lemmatize(word.lower()) for word in sentence_words]
# #     return sentence_words

# # # Function to convert sentence into bag of words
# # def bow(sentence):
# #     sentence_words = clean_up_sentence(sentence)
# #     bag = [0] * len(words)
# #     for s in sentence_words:
# #         for i, w in enumerate(words):
# #             if w == s:
# #                 bag[i] = 1
# #     return np.array([bag])

# # # Function to predict intent using Keras Model
# # def predict_class(sentence):
# #     input_data = bow(sentence)
# #     output_data = model.predict(input_data)[0]

# #     ERROR_THRESHOLD = 0.25
# #     results = [[i, r] for i, r in enumerate(output_data) if r > ERROR_THRESHOLD]
# #     results.sort(key=lambda x: x[1], reverse=True)

# #     return [{"intent": classes[r[0]], "probability": str(r[1])} for r in results]

# # # Function to get response
# # def getResponse(ints):
# #     if not ints:
# #         return "Sorry, I didn't understand that."
    
# #     tag = ints[0]['intent']
# #     for i in intents['intents']:
# #         if i['tag'] == tag:
# #             return random.choice(i['responses'])
    
# #     return "Sorry, I didn't understand that."

# # def chatbot_response(text):
# #     ints = predict_class(text)
# #     return getResponse(ints)

# # # Tkinter GUI setup (same as your original)
# # BG_GRAY = "#ABB2B9"
# # BG_COLOR = "#c5f0e3"
# # TEXT_COLOR = "#000000"
# # FONT = "Helvetica 14"
# # FONT_BOLD = "Helvetica 13 bold"

# # def send(event):
# #     msg = EntryBox.get("1.0", 'end-1c').strip()
# #     EntryBox.delete("0.0", END)
# #     if msg != '':
# #         ChatLog.config(state=NORMAL)
# #         ChatLog.insert(END, "You: " + msg + '\n\n')
# #         ChatLog.config(foreground=TEXT_COLOR, font=("Verdana", 12))

# #         res = chatbot_response(msg)
# #         ChatLog.insert(END, "Bot: " + res + '\n\n')

# #         ChatLog.config(state=DISABLED)
# #         ChatLog.yview(END)

# # # Create main window
# # base = Tk()
# # base.title("E-Commerce Chatbot")
# # base.resizable(width=False, height=False)
# # base.configure(width=600, height=600, bg=BG_COLOR)

# # # Header
# # head_label = Label(base, bg=BG_COLOR, fg=TEXT_COLOR, text="Welcome to E-Commerce Chatbot", font=FONT_BOLD, pady=10)
# # head_label.place(relwidth=1)

# # # Chat window
# # ChatLog = Text(base, bd=0, bg=BG_COLOR, fg=TEXT_COLOR, font=FONT_BOLD)
# # ChatLog.config(state=DISABLED)

# # # Scrollbar
# # scrollbar = Scrollbar(base, command=ChatLog.yview, cursor="heart")
# # ChatLog['yscrollcommand'] = scrollbar.set

# # # Entry box
# # EntryBox = Text(base, bg="white", width="29", height="5", font="Arial", background="#dddddd")
# # EntryBox.bind("<Return>", send)

# # # Send button
# # SendButton = Button(base, font=("Verdana", 12, 'bold'), text="Send", width="12", height=15,
# #                     bd=0, bg="#ed9061", activebackground="#3c9d9b", fg='#ffffff',
# #                     command=lambda: send(None))

# # # Layout Adjustments
# # scrollbar.place(x=575, y=6, height=600)
# # ChatLog.place(x=5, y=40, height=500, width=570)
# # EntryBox.place(x=0, y=540, height=60, width=450)
# # SendButton.place(x=450, y=540, height=60, width=125)

# # base.mainloop()


import nltk
import numpy as np
import tensorflow as tf
import json
import random
import pickle
import ssl
from nltk.stem import WordNetLemmatizer
import tkinter
from tkinter import *
from tkinter import messagebox

# Handle SSL certificate issues and download required NLTK data
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

# Download required NLTK data if not already present
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('tokenizers/punkt_tab')
    nltk.data.find('corpora/wordnet')
except LookupError:
    print("Downloading required NLTK data...")
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)
    nltk.download('wordnet', quiet=True)
    print("NLTK data downloaded successfully!")

# Initialize components
lemmatizer = WordNetLemmatizer()

try:
    # Load TensorFlow Lite Model
    interpreter = tf.lite.Interpreter(model_path="chatbot_new_model.tflite")
    interpreter.allocate_tensors()

    # Get model input/output details
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    # Load required data
    words = pickle.load(open('words.pkl', 'rb'))
    classes = pickle.load(open('classes.pkl', 'rb'))
    intents = json.loads(open('intents_v1.json').read())
    
    print("Model and data loaded successfully!")
    
except Exception as e:
    print(f"Error loading model or data: {e}")
    messagebox.showerror("Error", f"Failed to load model or data files: {e}")
    exit()

# Function to preprocess input sentence
def clean_up_sentence(sentence):
    try:
        sentence_words = nltk.word_tokenize(sentence)
        sentence_words = [lemmatizer.lemmatize(word.lower()) for word in sentence_words]
        return sentence_words
    except Exception as e:
        print(f"Error in clean_up_sentence: {e}")
        # Fallback to simple tokenization
        import re
        words = re.findall(r'\b\w+\b', sentence.lower())
        return [lemmatizer.lemmatize(word) for word in words]

# Function to convert sentence into bag of words
def bow(sentence):
    sentence_words = clean_up_sentence(sentence)
    bag = [0] * len(words)
    for s in sentence_words:
        for i, w in enumerate(words):
            if w == s:
                bag[i] = 1
    return np.array([bag], dtype=np.float32)

# Function to predict intent using TensorFlow Lite Model
def predict_class(sentence):
    try:
        input_data = bow(sentence)

        # Set input tensor
        interpreter.set_tensor(input_details[0]['index'], input_data)

        # Run inference
        interpreter.invoke()

        # Get output tensor
        output_data = interpreter.get_tensor(output_details[0]['index'])

        # Process results
        ERROR_THRESHOLD = 0.25
        results = [[i, r] for i, r in enumerate(output_data[0]) if r > ERROR_THRESHOLD]
        results.sort(key=lambda x: x[1], reverse=True)

        return [{"intent": classes[r[0]], "probability": str(r[1])} for r in results]
    
    except Exception as e:
        print(f"Error in predict_class: {e}")
        return []

# Function to get response based on predicted intent
def getResponse(ints):
    if not ints:
        return "Sorry, I didn't understand that. Could you please rephrase your question?"
    
    tag = ints[0]['intent']
    for i in intents['intents']:
        if i['tag'] == tag:
            return random.choice(i['responses'])
    
    return "Sorry, I didn't understand that. Could you please try asking something else?"

# Function to handle chatbot response
def chatbot_response(text):
    if not text.strip():
        return "Please enter a message."
    
    try:
        ints = predict_class(text)
        return getResponse(ints)
    except Exception as e:
        print(f"Error in chatbot_response: {e}")
        return "Sorry, I encountered an error. Please try again."

# GUI using Tkinter
BG_GRAY = "#ABB2B9"
BG_COLOR = "#c5f0e3"
TEXT_COLOR = "#000000"
FONT = "Helvetica 14"
FONT_BOLD = "Helvetica 13 bold"

def send(event=None):
    msg = EntryBox.get("1.0", 'end-1c').strip()
    EntryBox.delete("0.0", END)
    
    if msg != '':
        ChatLog.config(state=NORMAL)
        ChatLog.insert(END, "You: " + msg + '\n\n')
        ChatLog.config(foreground=TEXT_COLOR, font=("Verdana", 12))

        # Show typing indicator
        ChatLog.insert(END, "Bot: Typing...\n\n")
        ChatLog.config(state=DISABLED)
        ChatLog.yview(END)
        ChatLog.update()

        # Get response
        res = chatbot_response(msg)
        
        # Remove typing indicator and add actual response
        ChatLog.config(state=NORMAL)
        ChatLog.delete("end-3l", "end-1l")
        ChatLog.insert(END, "Bot: " + res + '\n\n')
        ChatLog.config(state=DISABLED)
        ChatLog.yview(END)

def clear_chat():
    ChatLog.config(state=NORMAL)
    ChatLog.delete(1.0, END)
    ChatLog.config(state=DISABLED)

# Create main window
base = Tk()
base.title("E-Commerce Chatbot")
base.resizable(width=False, height=False)
base.configure(width=650, height=650, bg=BG_COLOR)

# Header
head_label = Label(base, bg=BG_COLOR, fg=TEXT_COLOR, text="Welcome to E-Commerce Chatbot", font=FONT_BOLD, pady=10)
head_label.place(relwidth=1)

# Chat window
ChatLog = Text(base, bd=0, bg=BG_COLOR, fg=TEXT_COLOR, font=FONT_BOLD, wrap=WORD)
ChatLog.config(state=DISABLED)

# Add welcome message
ChatLog.config(state=NORMAL)
ChatLog.insert(END, "Bot: Hello! Welcome to our E-Commerce Chatbot. How can I help you today?\n\n")
ChatLog.config(state=DISABLED)

# Scrollbar
scrollbar = Scrollbar(base, command=ChatLog.yview, cursor="heart")
ChatLog['yscrollcommand'] = scrollbar.set

# Entry box with placeholder
EntryBox = Text(base, bg="white", width="29", height="5", font="Arial", background="#f0f0f0")
EntryBox.bind("<Return>", send)
EntryBox.bind("<Shift-Return>", lambda e: None)  # Allow Shift+Enter for new line

# Send button
SendButton = Button(base, font=("Verdana", 12, 'bold'), text="Send", width="10", height=2,
                    bd=0, bg="#ed9061", activebackground="#3c9d9b", fg='#ffffff',
                    command=send)

# Clear button
ClearButton = Button(base, font=("Verdana", 10, 'bold'), text="Clear", width="8", height=2,
                     bd=0, bg="#ff6b6b", activebackground="#ff5252", fg='#ffffff',
                     command=clear_chat)

# Layout Adjustments
scrollbar.place(x=620, y=40, height=500)
ChatLog.place(x=5, y=40, height=500, width=615)
EntryBox.place(x=5, y=550, height=80, width=480)
SendButton.place(x=490, y=550, height=40, width=80)
ClearButton.place(x=575, y=550, height=40, width=70)

# Instructions label
instruction_label = Label(base, bg=BG_COLOR, fg="#666666", 
                         text="Press Enter to send • Shift+Enter for new line", 
                         font=("Arial", 10), pady=5)
instruction_label.place(x=5, y=630)

# Focus on entry box
EntryBox.focus_set()

# Handle window closing
def on_closing():
    if messagebox.askokcancel("Quit", "Do you want to quit the chatbot?"):
        base.destroy()

base.protocol("WM_DELETE_WINDOW", on_closing)

print("Chatbot GUI initialized successfully!")
base.mainloop()