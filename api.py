import google.generativeai as genai

# 🔑 Put your actual key here before running
API_KEY = "AIzaSyC5FesYIB4cTnUvtsV03rL1e2DDBiY7uCE"

genai.configure(api_key=API_KEY)

print("\n=== Models available for your API key ===\n")
models = genai.list_models()

for m in models:
    print("-", m.name)
