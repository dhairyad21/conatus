import speech_recognition as sr

import pyttsx3
import win32com.client
from wikipedia import languages

speaker= win32com.client.Dispatch("SAPI.SpVoice")

def say(text):
    engine = pyttsx3.init()
    engine.say(text)
    engine.runAndWait()
def takeCommand():
    r = sr.Recognizer()
    with sr.Microphone() as source:
        r.pause_threshold = 1
        audio =r.listen(source)
        try:
            query = r.recognize_google(audio, language= "en-in")
            print(f"User said:{query}")
            return query
        except Exception as e:
            return "Some Error Occurred. Sorry from Jarvis"
# while 1:
#     print("enter the word you")
#     s= input()
#     speaker.Speak(s)
#     print("listening...")
#     text= takeCommand()
#     say(text)


if __name__ == '__main__':
    print('PyCharm')
    say("Hello I am Jarvis AI")
    while True:
        print("listening...")
        text= takeCommand()
        say(text)
