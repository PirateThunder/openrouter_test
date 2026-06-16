from openai import OpenAI
import os
from dotenv import load_dotenv
import httpx

load_dotenv()
AI_API_KEY=os.getenv("AI_API_KEY")

proxy_url = "socks5h://127.0.0.1:3066"
http_client = httpx.Client(proxy=proxy_url)

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=AI_API_KEY,
    http_client=http_client
)

def ask_ai(prompt, model="gpt-4o-mini"):
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "user", "content": prompt}
            ]
        )
        
        return response.choices[0].message.content

    except Exception as e:
        return f"Ошибка: {e}"

user_question = input("Ваш вопрос: ")
answer = ask_ai(user_question, "qwen/qwen3.6-35b-a3b")
print(f"Ответ ИИ:\n{answer}")
