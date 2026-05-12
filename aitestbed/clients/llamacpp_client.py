"""
llama.cpp client adapter for the 6G AI Traffic Testbed.

llama-server exposes an OpenAI-compatible API. This client leverages the OpenAI SDK
with a configurable base URL to target a llama-server.
"""

import os
import time
import json
import mimetypes
import threading
import urllib.parse
import urllib.request
from typing import Iterator, Optional
import base64

from openai import OpenAI

from .base import (
    LLMClient,
    ChatMessage,
    ChatResponse,
    StreamingResponse,
    ToolCall,
    estimate_payload_bytes,
)


class LLamaCppClient(LLMClient):
    """
    llama-server API client adapter with traffic metrics collection.

    Uses the OpenAI-compatible API endpoint exposed by llama-server.
    """

    DEFAULT_BASE_URL = "http://localhost:8090/v1"

    # default url to upload images (using the python uploadserver)
    DEFAULT_IMAGE_UPLOAD_URL = "http://localhost:8091"
    # default url to images from llama.cpp server 
    DEFAULT_LLAMA_IMAGE_URL = "http://file-server:8091"

    def __init__(self, api_key: Optional[str] = None, base_url: Optional[str] = None):
        """
        Initialize the llama.cpp client.

        Args:
            api_key: Optional API key (if your llama-server deployment requires it).
            base_url: Base URL for the llama-server OpenAI-compatible API.
        """
        api_key = api_key or os.environ.get("LLAMACPP_API_KEY") or "llama-server"
        base_url = base_url or os.environ.get("LLAMACPP_BASE_URL") or self.DEFAULT_BASE_URL
        base_url = self._normalize_base_url(base_url)
        image_upload_url = os.environ.get("UPLOAD_IMAGE_URL") or self.DEFAULT_IMAGE_UPLOAD_URL
        image_upload_url = image_upload_url.rstrip("/")

        image_url = os.environ.get("LLAMA_IMAGE_URL")
        if image_url is None:
            image_url = self.DEFAULT_LLAMA_IMAGE_URL
        #else:
        #    image_url = image_upload_url
        image_url = image_url.rstrip("/")

        print(f"LLamaCppClient base_url:{base_url}")
        print(f"LLamaCppClient image_upload_url:{image_upload_url}")

        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.image_upload_url = image_upload_url
        self.image_url = image_url

    @property
    def provider(self) -> str:
        return "llamacpp"

    def chat(
        self,
        messages: list[ChatMessage],
        model: str,
        stream: bool = False,
        tools: Optional[list[dict]] = None,
        **kwargs
    ) -> ChatResponse | Iterator[str]:
        if stream:
            return self._chat_stream_generator(messages, model, **kwargs)
        return self._chat_sync(messages, model, tools, **kwargs)

    def _chat_sync(
        self,
        messages: list[ChatMessage],
        model: str,
        tools: Optional[list[dict]] = None,
        **kwargs
    ) -> ChatResponse:
        api_messages = [m.to_dict() for m in messages]

        params = {
            "model": model,
            "messages": api_messages,
            **kwargs,
        }
        if tools:
            params["tools"] = tools

        request_bytes = estimate_payload_bytes(params)
        request_payload = {
            "format": "llamacpp.chat.completions.create",
            "payload": params,
        }

        t_start = time.time()
        response = self.client.chat.completions.create(**params)
        t_end = time.time()

        content = self._extract_message_content(response.choices[0].message.content)
        usage = response.usage

        tool_calls: list[ToolCall] = []
        if response.choices and response.choices[0].message.tool_calls:
            for tc in response.choices[0].message.tool_calls:
                try:
                    args = json.loads(tc.function.arguments)
                except json.JSONDecodeError:
                    args = {"raw": tc.function.arguments}
                tool_calls.append(ToolCall(
                    id=tc.id,
                    name=tc.function.name,
                    arguments=args,
                ))

        response_dump = response.model_dump() if hasattr(response, "model_dump") else response
        response_bytes = estimate_payload_bytes(response_dump)
        response_payload = {
            "format": "llamacpp.chat.completions.response",
            "payload": response_dump,
        }

        tokens_in = usage.prompt_tokens if usage else None
        tokens_out = usage.completion_tokens if usage else None
        if tokens_in is None:
            tokens_in = self.estimate_message_tokens(messages, model)
        if tokens_out is None:
            tokens_out = self.estimate_tokens(content, model)

        return ChatResponse(
            content=content,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            total_tokens=usage.total_tokens if usage else None,
            latency_sec=t_end - t_start,
            model=response.model if hasattr(response, "model") else model,
            tool_calls=tool_calls,
            raw_response=response,
            request_bytes=request_bytes,
            response_bytes=response_bytes,
            request_payload=request_payload,
            response_payload=response_payload,
        )

    def _chat_stream_generator(
        self,
        messages: list[ChatMessage],
        model: str,
        **kwargs
    ) -> Iterator[str]:
        api_messages = [m.to_dict() for m in messages]

        response = self.client.chat.completions.create(
            model=model,
            messages=api_messages,
            stream=True,
            **kwargs,
        )

        for chunk in response:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    def chat_streaming(
        self,
        messages: list[ChatMessage],
        model: str,
        **kwargs
    ) -> StreamingResponse:
        api_messages = [m.to_dict() for m in messages]

        params = {
            "model": model,
            "messages": api_messages,
            "stream": True,
            **kwargs,
        }
        request_bytes = estimate_payload_bytes(params)
        request_payload = {
            "format": "llamacpp.chat.completions.create",
            "payload": params,
        }

        streaming_response = StreamingResponse()
        streaming_response.t_request_start = time.time()
        streaming_response.request_bytes = request_bytes
        streaming_response.model = model
        streaming_response.request_payload = request_payload

        response = self.client.chat.completions.create(**params)

        for chunk in response:
            now = time.time()
            chunk_dict = chunk.model_dump() if hasattr(chunk, "model_dump") else chunk
            chunk_bytes = estimate_payload_bytes(chunk_dict)
            streaming_response.response_events.append({
                "format": "llamacpp.chat.completions.chunk",
                "timestamp": now,
                "bytes": chunk_bytes,
                "payload": chunk_dict,
            })

            if getattr(chunk, "usage", None):
                usage = chunk.usage
                streaming_response.tokens_in = getattr(usage, "prompt_tokens", None)
                streaming_response.tokens_out = getattr(usage, "completion_tokens", None)
                streaming_response.add_event_bytes(chunk_bytes)
                continue

            if chunk.choices and chunk.choices[0].delta.content:
                content = chunk.choices[0].delta.content
                streaming_response.add_chunk(content, chunk_bytes=chunk_bytes, timestamp=now)
            else:
                streaming_response.add_event_bytes(chunk_bytes)

        if streaming_response.tokens_in is None:
            streaming_response.tokens_in = self.estimate_message_tokens(messages, model)
        if streaming_response.tokens_out is None:
            streaming_response.tokens_out = self.estimate_tokens(streaming_response.total_content, model)

        streaming_response.response_payload = {
            "format": "llamacpp.chat.completions.response_summary",
            "payload": {
                "content": streaming_response.total_content,
                "tokens_in": streaming_response.tokens_in,
                "tokens_out": streaming_response.tokens_out,
            },
        }

        return streaming_response

    def generate_content_with_image_streaming(
        self,
        prompt: str,
        images_path: str,
        model: str,
        upload_interval_seconds: float,
        delay: int,
        **kwargs
    ) -> StreamingResponse:
        """
        Generate content from an image and text prompt (multimodal).
        Execute a single streaming turn with chunk timing.
        Args:
            prompt: Text prompt
            images_path: Path to the image files
            model: Model identifier
            upload_interval_seconds: image upload periodicity
            delay: delay in second before sending prompt
        """
        self.last_image = None
        self.request_image_bytes = 0

        upload_stop_event = threading.Event()
        #self.last_image = self._image_upload(images_path)
        upload_thread = threading.Thread(
            target=self._periodic_image_upload,
            args=(images_path, upload_interval_seconds, upload_stop_event),
            daemon=True,
        )
        upload_thread.start()


        # Wait Delay sec before sending the prompt with the last image
        # That mimic the event triggered by the user in live AI mode
        while self.last_image is None:
            time.sleep(delay) 

        url = urllib.parse.urljoin(f"{self.image_url}/", urllib.parse.quote(self.last_image))        
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": { "url":f"{url}"}},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        params = {
            "model": model,
            "messages": messages,
            "stream": True,
            **kwargs,
        }
        if "stream_options" not in params:
            params["stream_options"] = {"include_usage": True}
        # Add last image POST size
        request_bytes = estimate_payload_bytes(params) + self.request_image_bytes 
        request_payload = {
            "format": "openai.chat.completions.create",
            "payload": params,
        }

        try:
            streaming_response = StreamingResponse()
            streaming_response.t_request_start = time.time()
            streaming_response.request_bytes = request_bytes
            streaming_response.model = model
            streaming_response.request_payload = request_payload

            response = self.client.chat.completions.create(**params)

            for chunk in response:
                now = time.time()
                chunk_dict = chunk.model_dump() if hasattr(chunk, "model_dump") else chunk
                chunk_bytes = estimate_payload_bytes(chunk_dict)
                streaming_response.response_events.append({
                    "format": "llamacpp.chat.completions.chunk",
                    "timestamp": now,
                    "bytes": chunk_bytes,
                    "payload": chunk_dict,
                })

                if getattr(chunk, "usage", None):
                    usage = chunk.usage
                    streaming_response.tokens_in = getattr(usage, "prompt_tokens", None)
                    streaming_response.tokens_out = getattr(usage, "completion_tokens", None)
                    streaming_response.add_event_bytes(chunk_bytes)
                    continue

                if chunk.choices and chunk.choices[0].delta.content:
                    content = chunk.choices[0].delta.content
                    streaming_response.add_chunk(content, chunk_bytes=chunk_bytes, timestamp=now)
                else:
                    streaming_response.add_event_bytes(chunk_bytes)
        finally:
            # Delay just to send few images after the end
            time.sleep(2) 
            upload_stop_event.set()
            upload_thread.join(timeout=5)

        if streaming_response.tokens_in is None:
            streaming_response.tokens_in = self.estimate_message_tokens(messages, model)
        if streaming_response.tokens_out is None:
            streaming_response.tokens_out = self.estimate_tokens(streaming_response.total_content, model)

        streaming_response.response_payload = {
            "format": "llamacpp.chat.completions.response_summary",
            "payload": {
                "content": streaming_response.total_content,
                "tokens_in": streaming_response.tokens_in,
                "tokens_out": streaming_response.tokens_out,
            },
        }

        return streaming_response
    

    def _periodic_image_upload(self, images_path: str, interval_seconds: float, stop_event: threading.Event) -> None:
        while not stop_event.is_set():
            try:
                if os.path.isdir(images_path):
                    for entry in os.scandir(images_path):
                        if stop_event.is_set():
                            break
                        if not entry.is_file():
                            continue
                        name = entry.name.lower()
                        if not (
                            name.endswith(".png")
                            or name.endswith(".jpg")
                            or name.endswith(".jpeg")
                        ):
                            continue
                        self.last_image = self._image_upload(entry.path)
                        stop_event.wait(interval_seconds)
                else:
                    self.last_image = self._image_upload(images_path)
            except Exception:
                pass


    def _image_upload(self, image_path):
        filename = os.path.basename(image_path)
        content_type = mimetypes.guess_type(filename)[0] or "application/octet-stream"
        boundary = f"----aitestbed-{time.time_ns()}"

        with open(image_path, "rb") as image_file:
            image_bytes = image_file.read()

        body = b"".join([
            f"--{boundary}\r\n".encode("utf-8"),
            (
                f'Content-Disposition: form-data; name="files"; filename="{filename}"\r\n'
            ).encode("utf-8"),
            f"Content-Type: {content_type}\r\n\r\n".encode("utf-8"),
            image_bytes,
            b"\r\n",
            f"--{boundary}--\r\n".encode("utf-8"),
        ])
        self.request_image_bytes = len(body)
        upload_req = urllib.request.Request(
            self.image_upload_url+"/upload",
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
        with urllib.request.urlopen(upload_req):
            pass
        return filename


    def generate_content_with_image(
        self,
        prompt: str,
        image_path: str,
        model: str,
        **kwargs
    ) -> ChatResponse:
        """
        Generate content from an image and text prompt (multimodal).

        Args:
            prompt: Text prompt
            image_path: Path to the image file
            model: Model identifier
        """
        #import PIL.Image

        # Load image
        #image = PIL.Image.open(image_path)

        filename = self._image_upload(image_path)

        #url = urllib.parse.urljoin(f"{self.image_upload_url}/", urllib.parse.quote(filename))
        url = urllib.parse.urljoin(f"{self.image_url}/", urllib.parse.quote(filename))
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": { "url":f"{url}"}},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        params = {
            "model": model,
            "messages": messages,
            **kwargs,
        }

        request_bytes = estimate_payload_bytes(params)
        request_payload = {
            "format": "llamacpp.chat.completions.create",
            "payload": params,
        }

        t_start = time.time()
        response = self.client.chat.completions.create(**params)
        t_end = time.time()

        content = self._extract_message_content(response.choices[0].message.content)
        usage = response.usage

        response_dump = response.model_dump() if hasattr(response, "model_dump") else response
        response_bytes = estimate_payload_bytes(response_dump)
        response_payload = {
            "format": "llamacpp.chat.completions.response",
            "payload": response_dump,
        }

        tokens_in = usage.prompt_tokens if usage else None
        tokens_out = usage.completion_tokens if usage else None
        if tokens_in is None:
            tokens_in = self.estimate_tokens(prompt, model)
        if tokens_out is None:
            tokens_out = self.estimate_tokens(content, model)

        return ChatResponse(
            content=content,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            total_tokens=usage.total_tokens if usage else None,
            latency_sec=t_end - t_start,
            model=response.model if hasattr(response, "model") else model,
            request_bytes=request_bytes,
            response_bytes=response_bytes,
            request_payload=request_payload,
            response_payload=response_payload,
        )

    @staticmethod
    def _normalize_base_url(base_url: str) -> str:
        base_url = base_url.rstrip("/")
        if not base_url.endswith("/v1"):
            base_url = f"{base_url}/v1"
        return base_url

    @staticmethod
    def _extract_message_content(content) -> str:
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict):
                    text = item.get("text")
                    if text:
                        parts.append(text)
                elif isinstance(item, str):
                    parts.append(item)
            return "".join(parts)
        return str(content)
