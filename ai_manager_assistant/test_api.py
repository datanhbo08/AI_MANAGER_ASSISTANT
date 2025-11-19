# test_api.py
import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv('GROQ_API_KEY')

print("=" * 50)
print("🔍 TESTING GROQ API KEY")
print("=" * 50)

print(f"API Key from .env: {API_KEY}")

if not API_KEY or API_KEY == "your_actual_groq_api_key_here":
    print("❌ ERROR: No valid API key found in .env file")
else:
    try:
        client = Groq(api_key=API_KEY)
        print("✅ API Key format looks good")
        
        # Test với model mới nhất
        models_to_try = [
            "llama-3.1-70b-versatile",  # Model mới nhất
            "llama-3.1-8b-instant",     # Model nhanh
            "mixtral-8x7b-32768",       # Alternative
        ]
        
        for model in models_to_try:
            try:
                print(f"\n🔄 Testing model: {model}")
                response = client.chat.completions.create(
                    messages=[{"role": "user", "content": "Say just 'Hello'"}],
                    model=model,
                    max_tokens=10
                )
                print(f"✅ {model} - WORKING!")
                print(f"🤖 AI Response: {response.choices[0].message.content}")
                break  # Dừng khi tìm thấy model hoạt động
            except Exception as e:
                print(f"❌ {model} - Failed: {e}")
        
    except Exception as e:
        print(f"❌ API ERROR: {e}")

print("=" * 50)