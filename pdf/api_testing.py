import google.generativeai as genai

# Replace with your Gemini API key
API_KEY = "AIzaSyBQXkWWUx8EwE2rCsS-dypzwzBhbKJKigc"

# Configure the key
genai.configure(api_key=API_KEY)

# Initialize model (use 'gemini-pro' or 'gemini-1.5-pro' depending on your access)
model = genai.GenerativeModel(model_name="models/gemini-2.5-pro")
models = genai.list_models()
print(models)


# Make a simple test request
try:
    response = model.generate_content("Hello Gemini! Are you working?")
    print("✅ API Key is working.")
    print("Response:", response.text)
except Exception as e:
    print("❌ API Key test failed.")
    print("Error:", e)
