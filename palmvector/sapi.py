"""Adapted from GestureRC. One offline SAPI5 engine per child process."""
import sys


def speak(text):
    import pyttsx3
    engine = pyttsx3.init("sapi5")
    try:
        engine.setProperty("volume", 1.0)
        engine.say(text)
        engine.runAndWait()
    finally:
        engine.stop()


if __name__ == "__main__":
    speak(sys.stdin.buffer.read().decode("utf-8"))
