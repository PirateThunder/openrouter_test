import os
import base64
import json        # ← 1. добавлено
import re          # ← 2. добавлено
import time
import requests
import httpx
from dataclasses import dataclass, field
from typing import Optional, List, Union, Dict, Any
from dotenv import load_dotenv

import litellm
from litellm import completion, image_generation, transcription, speech
from openai import OpenAI  # ← 3. добавлено

load_dotenv()

@dataclass
class AIResponse:
    text: Optional[str] = None
    images: List[str] = field(default_factory=list)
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
        
        if proxy:
            litellm.client_session = httpx.Client(proxy=proxy)
            litellm.aclient_session = httpx.AsyncClient(proxy=proxy)
        
        os.environ["OPENROUTER_API_KEY"] = self.api_key
        os.environ["OPENAI_API_KEY"] = self.api_key

        # ← 4. добавлено: OpenAI клиент для image generation
        http_client = httpx.Client(proxy=proxy) if proxy else None
        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=self.api_key,
            http_client=http_client
        )

    # ═══════════════════════════════════════════════════════
    # TEXT (без изменений)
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
            return response
        
        return AIResponse(
            text=response.choices[0].message.content,
            cost=response._hidden_params.get("response_cost"),
            model=response.model
        )

    # ═══════════════════════════════════════════════════════
    # IMAGE — отступы исправлены, openrouter/ префикс убирается
    # ═══════════════════════════════════════════════════════
    def generate_image(
        self,
        prompt: str,
        model: str = "google/gemini-2.5-flash-image",
        aspect_ratio: str = "16:9",
        image_size: str = "2K",
        **kwargs
    ) -> AIResponse:
        if model.startswith("openrouter/"):
            model = model[11:]
        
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
        
        # ДЕБАГ: выводим сырой JSON
        raw_text = raw_response.text
        print(f"\n[DEBUG] Raw response:\n{raw_text[:2000]}...\n")
        
        data = json.loads(raw_text)
        message = data["choices"][0]["message"]
        
        text = message.get("content") or ""
        images = []
        
        # 1. Стандартное поле OpenRouter — message.images
        if "images" in message:
            print(f"[DEBUG] Found 'images' field with {len(message['images'])} items")
            for img in message["images"]:
                url = img.get("image_url", {}).get("url") if isinstance(img, dict) else None
                if url:
                    images.append(url)
                    print(f"[DEBUG] Image URL found: {url[:100]}...")
        
        # 2. Fallback: base64 или URL внутри текста
        if not images and text:
            print(f"[DEBUG] No images field, checking text content...")
            # Markdown image: ![alt](url)
            md = re.search(r'!\[.*?\]\((https?://[^)]+|data:image/[^;]+;base64,[^)]+)\)', text)
            if md:
                images.append(md.group(1))
                text = re.sub(r'!\[.*?\]\((https?://[^)]+|data:image/[^;]+;base64,[^)]+\)', '', text).strip()
                print(f"[DEBUG] Found markdown image")
            else:
                # Plain data URL
                dataurl = re.search(r'(data:image/[^;]+;base64,[A-Za-z0-9+/=]+)', text)
                if dataurl:
                    images.append(dataurl.group(1))
                    text = text.replace(dataurl.group(1), '').strip()
                    print(f"[DEBUG] Found data URL in text")
                else:
                    # Plain HTTP URL
                    url_match = re.search(r'(https?://\S+\.(?:png|jpg|jpeg|gif|webp))', text, re.IGNORECASE)
                    if url_match:
                        images.append(url_match.group(1))
                        text = text.replace(url_match.group(1), '').strip()
                        print(f"[DEBUG] Found HTTP URL in text")
        
        # 3. Fallback: проверяем поле tool_calls или другие поля
        if not images:
            for key in ["tool_calls", "function_call", "attachments"]:
                if key in message:
                    print(f"[DEBUG] Found unexpected field: {key}")
        
        print(f"[DEBUG] Total images extracted: {len(images)}")
        
        return AIResponse(
            text=text,
            images=images,
            model=model
        )

    # ═══════════════════════════════════════════════════════
    # AUDIO (без изменений)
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
    # VIDEO (без изменений)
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
    # УТИЛИТЫ (без изменений)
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
    
    # 2. Изображение — можно передавать с openrouter/ или без
    img = ai.generate_image(
        "Киберпанк город ночью, неоновые огни, дождь",
        model="openrouter/google/gemini-2.5-flash-image",  # ← работает, префикс убирается автоматически
        aspect_ratio="16:9",
        image_size="2K"
    )
    if img.images:
        ai.save_base64(img.images[0], "cyberpunk.png")
        print("Фото сохранено!")
    else:
        print("❌ Фото не пришло")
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