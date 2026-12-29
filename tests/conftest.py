import os

# Tests never use a real key or network.
os.environ["GROQ_API_KEY"] = ""
