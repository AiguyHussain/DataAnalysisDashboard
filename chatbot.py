import os
import google.generativeai as genai

# Load environment variable
from dotenv import load_dotenv
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Gemini API key not found in .env file.")

genai.configure(api_key=api_key)

class Chatbot:
    def __init__(self):
        self.model = genai.GenerativeModel("gemini-2.5-flash")

    def get_response(self, user_input: str) -> str:
        prompt = f"""
        You are a friendly assistant for a Streamlit Data Analysis Dashboard project.
        When user asks questions, explain the purpose, features, and functions of the app in simple terms.

        Example topics you can talk about:
        - What this dashboard does
        - How to upload CSV files
        - What each menu (Data Summary, Visualization, Missing Data, etc.) means
        - How it helps in data analysis

        User: {user_input}
        """
        try:
            response = self.model.generate_content(prompt)
            return response.text
        except Exception as e:
            return f"Error: {str(e)}"
