import os
import base64
import httpx
from dataclasses import dataclass
from typing import Optional, List, Union, Literal
from dotenv import load_dotenv

# LiteLLM SDK
import litellm
from litellm import completion, image_generation, transcription, speech

load_dotenv()

@dataclass
class AIResponse:
    """Универсальный контейнер ответа"""
    text: Optional[str] = None
    images: List[str] = None        # список base64 или URL
    audio: Optional[bytes] = None   # raw audio bytes
    video_url: Optional[str] = None  # URL на сгенерированное видео
    cost: Optional[float] = None
    model: Optional[str] = None
    
    def __post_init__(self):
        if self.images is None:
            self.images = []

class UniversalAI:
    def __init__(
        self,
        api_key: Optional[str] = None,
        proxy: Optional[str] = None,  # "socks5h://127.0.0.1:3066"
        default_model: str = "openrouter/qwen/qwen3.6-35b-a3b"
    ):
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY")
        self.default_model = default_model
        
        # Настройка прокси для LiteLLM (через httpx)
        if proxy:
            litellm.client_session = httpx.Client(proxy=proxy)
        
        # Указываем API ключ для OpenRouter
        os.environ["OPENROUTER_API_KEY"] = self.api_key
    
    # ─── TEXT ─────────────────────────────────────────────
    def chat(
        self,
        prompt: str,
        model: Optional[str] = None,
        system: Optional[str] = None,
        stream: bool = False,
        **kwargs
    ) -> AIResponse:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        
        response = completion(
            model=model or self.default_model,
            messages=messages,
            stream=stream,
            **kwargs
        )
        
        if stream:
            return response  # генератор для streaming
        
        return AIResponse(
            text=response.choices[0].message.content,
            cost=response._hidden_params.get("response_cost"),
            model=response.model
        )
    
    # ─── IMAGE ────────────────────────────────────────────
    def generate_image(
        self,
        prompt: str,
        model: str = "openrouter/google/gemini-2.5-flash-image",
        size: str = "1024x1024",      # 1024x1024, 1536x1024, 1024x1536...
        quality: str = "standard",    # low, standard, medium, high
        n: int = 1,
        **kwargs
    ) -> AIResponse:
        """
        size маппится LiteLLM в aspect_ratio для OpenRouter:
        1024x1024 → 1:1, 1536x1024 → 3:2, 1024x1536 → 2:3, 1792x1024 → 16:9
        """
        response = image_generation(
            model=model,
            prompt=prompt,
            size=size,
            quality=quality,
            n=n,
            **kwargs
        )
        
        images = []
        for item in response.data:
            if item.b64_json:
                images.append(item.b64_json)
            elif item.url:
                images.append(item.url)
        
        return AIResponse(
            images=images,
            cost=response._hidden_params.get("response_cost"),
            model=model
        )
    
    # ─── AUDIO (Text-to-Speech) ───────────────────────────
    def speak(
        self,
        text: str,
        model: str = "openai/tts-1",  # или openrouter/... если доступно
        voice: str = "alloy",
        **kwargs
    ) -> AIResponse:
        response = speech(
            model=model,
            input=text,
            voice=voice,
            **kwargs
        )
        # response содержит audio bytes
        return AIResponse(
            audio=response.response,
            model=model
        )
    
    # ─── AUDIO (Speech-to-Text) ───────────────────────────
    def transcribe(
        self,
        audio_file_path: str,
        model: str = "openai/whisper-1",
        **kwargs
    ) -> AIResponse:
        with open(audio_file_path, "rb") as audio_file:
            response = transcription(
                model=model,
                file=audio_file,
                **kwargs
            )
        return AIResponse(
            text=response.text,
            model=model
        )
    
    # ─── VIDEO (через OpenRouter асинхронный API) ────────
    def generate_video(
        self,
        prompt: str,
        model: str = "openrouter/luma-ai/seedance-2.0",
        duration: int = 5,
        resolution: str = "720p",
        **kwargs
    ) -> AIResponse:
        """
        OpenRouter video generation — асинхронный API /api/v1/videos.
        LiteLLM proxy поддерживает это через passthrough.
        Для прямого SDK-вызова используем requests.
        """
        import requests
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": model,
            "prompt": prompt,
            "duration": duration,
            "resolution": resolution,
            **kwargs
        }
        
        # 1. Создаём задачу
        resp = requests.post(
            "https://openrouter.ai/api/v1/videos",
            headers=headers,
            json=payload
        )
        job = resp.json()
        job_id = job["id"]
        
        # 2. Получаем результат (в реальном коде — polling с задержкой)
        result = requests.get(
            f"https://openrouter.ai/api/v1/videos/{job_id}",
            headers=headers
        ).json()
        
        return AIResponse(
            video_url=result.get("url"),
            model=model
        )
    
    # ─── Утилиты ─────────────────────────────────────────
    @staticmethod
    def save_image(base64_data: str, path: str):
        """Сохраняет base64-изображение в файл"""
        if base64_data.startswith("data:image"):
            base64_data = base64_data.split(",")[1]
        with open(path, "wb") as f:
            f.write(base64.b64decode(base64_data))
        print(f"Saved: {path}")
    
    @staticmethod
    def save_audio(audio_bytes: bytes, path: str):
        with open(path, "wb") as f:
            f.write(audio_bytes)
        print(f"Saved: {path}")


# ─── Использование ─────────────────────────────────────

ai = UniversalAI(proxy="socks5h://127.0.0.1:3066")

# Текст
resp = ai.chat("Объясни квантовую запутанность простыми словами")
print(resp.text)

# Картинка
img_resp = ai.generate_image(
    "Киберпанк город ночью, неоновые огни",
    size="800x600",  # 4:3
    quality="high"
)
if img_resp.images:
    ai.save_image(img_resp.images[0], "cyberpunk.png")

# Аудио (TTS)
# audio_resp = ai.speak("Привет, это тест голоса")
# ai.save_audio(audio_resp.audio, "voice.mp3")

# Видео (асинхронно)
# vid_resp = ai.generate_video("A cat playing piano", duration=1)
# print(vid_resp.video_url)
