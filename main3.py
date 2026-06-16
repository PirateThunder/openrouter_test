import os
import base64
import time
import requests
import httpx
from dataclasses import dataclass, field
from typing import Optional, List, Union, Dict, Any
from dotenv import load_dotenv

import litellm
from litellm import completion, image_generation, transcription, speech

load_dotenv()

@dataclass
class AIResponse:
    text: Optional[str] = None
    images: List[str] = field(default_factory=list)   # base64 или URL
    audio: Optional[bytes] = None
    video_url: Optional[str] = None
    cost: Optional[float] = None
    model: Optional[str] = None


class UniversalAI:
    def __init__(
        self,
        api_key: Optional[str] = None,
        proxy: Optional[str] = "socks5h://127.0.0.1:3066",
        default_text_model: str = "openrouter/google/gemma-4-31b-it:free",
    ):
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY") or os.getenv("AI_API_KEY")
        self.default_text_model = default_text_model
        
        # Прокси для LiteLLM
        if proxy:
            litellm.client_session = httpx.Client(proxy=proxy)
            litellm.aclient_session = httpx.AsyncClient(proxy=proxy)
        
        os.environ["OPENROUTER_API_KEY"] = self.api_key
        os.environ["OPENAI_API_KEY"] = self.api_key  # для LiteLLM fallback

    # ═══════════════════════════════════════════════════════
    # TEXT
    # ═══════════════════════════════════════════════════════
    def chat(
        self,
        prompt: str,
        model: Optional[str] = None,
        system: Optional[str] = None,
        stream: bool = False,
        **kwargs
    ) -> Union[AIResponse, Any]:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        
        response = completion(
            model=model or self.default_text_model,
            messages=messages,
            stream=stream,
            **kwargs
        )
        
        if stream:
            return response  # генератор
        
        return AIResponse(
            text=response.choices[0].message.content,
            cost=response._hidden_params.get("response_cost"),
            model=response.model
        )

    # ═══════════════════════════════════════════════════════
    # IMAGE — OpenRouter через completion() с extra_body
    # ═══════════════════════════════════════════════════════
    def generate_image(
    self,
    prompt: str,
    model: str = "openrouter/google/gemini-2.5-flash-image",
    aspect_ratio: str = "16:9",
    image_size: str = "2K",
    **kwargs
) -> AIResponse:
        """
        OpenRouter image generation через chat/completions.
        Используем with_raw_response, потому что openai SDK отрезает поле 'images'.
        """
        # OpenRouter: completion с modalities через raw response
        raw_response = self.client.with_raw_response.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            extra_body={
                "modalities": ["image", "text"],
                "image_config": {
                    "aspect_ratio": aspect_ratio,
                    "image_size": image_size,
                    **kwargs.get("image_config", {})
                }
            }
        )
        
        # Парсим сырой JSON — тут все поля на месте
        data = json.loads(raw_response.text)
        message = data["choices"][0]["message"]
        
        text = message.get("content") or ""
        images = []
        
        # 1. Проверяем стандартное поле OpenRouter — message.images
        if "images" in message:
            for img in message["images"]:
                url = img.get("image_url", {}).get("url")
                if url:
                    images.append(url)
        
        # 2. Fallback: иногда Gemini возвращает base64 прямо в content как markdown
        if not images and text:
            # Ищем ![...](data:image/...;base64,...) или просто data:image/...;base64,...
            markdown_match = re.search(r'!\[.*?\]\((data:image/[^;]+;base64,[^)]+)\)', text)
            if markdown_match:
                images.append(markdown_match.group(1))
                # Убираем markdown из текста
                text = re.sub(r'!\[.*?\]\(data:image/[^;]+;base64,[^)]+\)', '', text).strip()
            else:
                # Ищем просто data URL без markdown
                dataurl_match = re.search(r'(data:image/[^;]+;base64,[A-Za-z0-9+/=]+)', text)
                if dataurl_match:
                    images.append(dataurl_match.group(1))
                    text = text.replace(dataurl_match.group(1), '').strip()
        
        return AIResponse(
            text=text,
            images=images,
            model=model
        )

    # ═══════════════════════════════════════════════════════
    # AUDIO — TTS (Text-to-Speech)
    # ═══════════════════════════════════════════════════════
    def speak(
        self,
        text: str,
        model: str = "openai/tts-1",
        voice: str = "alloy",
        **kwargs
    ) -> AIResponse:
        resp = speech(
            model=model,
            input=text,
            voice=voice,
            **kwargs
        )
        return AIResponse(audio=resp.response, model=model)

    # ═══════════════════════════════════════════════════════
    # AUDIO — STT (Speech-to-Text)
    # ═══════════════════════════════════════════════════════
    def transcribe(
        self,
        audio_path: str,
        model: str = "openai/whisper-1",
        **kwargs
    ) -> AIResponse:
        with open(audio_path, "rb") as f:
            resp = transcription(
                model=model,
                file=f,
                **kwargs
            )
        return AIResponse(text=resp.text, model=model)

    # ═══════════════════════════════════════════════════════
    # VIDEO — OpenRouter async API
    # ═══════════════════════════════════════════════════════
    def generate_video(
        self,
        prompt: str,
        model: str = "openrouter/luma-ai/seedance-2.0",
        duration: int = 5,
        resolution: str = "720p",
        poll_interval: int = 5,
        max_wait: int = 300,
        **kwargs
    ) -> AIResponse:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        # 1. Создаём задачу
        r = requests.post(
            "https://openrouter.ai/api/v1/videos",
            headers=headers,
            json={
                "model": model,
                "prompt": prompt,
                "duration": duration,
                "resolution": resolution,
                **kwargs
            },
            proxies={"all": kwargs.get("proxy")} if kwargs.get("proxy") else None
        )
        r.raise_for_status()
        job = r.json()
        job_id = job["id"]
        
        # 2. Polling
        start = time.time()
        while time.time() - start < max_wait:
            status = requests.get(
                f"https://openrouter.ai/api/v1/videos/{job_id}",
                headers=headers
            ).json()
            
            if status.get("status") == "completed":
                return AIResponse(
                    video_url=status.get("url"),
                    model=model
                )
            elif status.get("status") == "failed":
                raise RuntimeError(f"Video generation failed: {status.get('error')}")
            
            time.sleep(poll_interval)
        
        raise TimeoutError("Video generation timed out")

    # ═══════════════════════════════════════════════════════
    # УТИЛИТЫ
    # ═══════════════════════════════════════════════════════
    @staticmethod
    def save_base64(data: str, path: str):
        if data.startswith("data:image"):
            data = data.split(",")[1]
        with open(path, "wb") as f:
            f.write(base64.b64decode(data))
        print(f"✅ Saved image: {path}")

    @staticmethod
    def save_bytes(data: bytes, path: str):
        with open(path, "wb") as f:
            f.write(data)
        print(f"✅ Saved file: {path}")


# ═══════════════════════════════════════════════════════════
# ПРИМЕР ИСПОЛЬЗОВАНИЯ
# ═══════════════════════════════════════════════════════════

if __name__ == "__main__":
    ai = UniversalAI(proxy="socks5h://127.0.0.1:3066")
    
    # 1. Текст
    r = ai.chat("Объясни квантовую запутанность простыми словами")
    print(f"\n📝 TEXT:\n{r.text}")
    
    # 2. Изображение (OpenRouter Gemini — 2K максимум для этой модели!)
    img = ai.generate_image(
        "Киберпанк город ночью, неоновые огни, дождь",
        model="openrouter/bytedance-seed/seedream-4.5",
        aspect_ratio="16:9",
        image_size="2K"   # ← 0.5K, 1K, 2K (4K только для gemini-3.x)
    )
    if img.images:
        ai.save_base64(img.images[0], "cyberpunk.png")
    if img.text:
        print(f"\n🖼️  Image description: {img.text}")
    
    # 3. Аудио TTS
    # audio = ai.speak("Привет, это тестовое сообщение")
    # ai.save_bytes(audio.audio, "voice.mp3")
    
    # 4. Видео (асинхронно, с polling)
    # vid = ai.generate_video(
    #     "A cat playing piano in a jazz bar",
    #     duration=5,
    #     resolution="720p"
    # )
    # print(f"\n🎬 Video URL: {vid.video_url}")
