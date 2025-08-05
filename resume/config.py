import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Get Together AI API key instead of OpenAI
TOGETHER_AI_API_KEY = os.getenv('TOGETHER_AI_API_KEY')

# Model Parameters for Together AI
MODEL_CONFIG = {
    'model': 'mistralai/Mistral-7B-Instruct-v0.1',  # replaced 'gpt_model'
    'temperature': 0.5,
    'max_length': 1000                         # renamed from 'max_tokens'
}
