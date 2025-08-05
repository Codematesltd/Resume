from flask.cli import load_dotenv
from together import Together
import os
api=os.getenv("TOGETHER_API_KEY")
client = Together(api_key=api)
load_dotenv()
response = client.chat.completions.create(
    model="mistralai/Mistral-7B-Instruct-v0.1",
    messages=[
      {
        "role": "user",
        "content": "What are some fun things to do in New York?"
      }
    ]
)
print(response.choices[0].message.content)
