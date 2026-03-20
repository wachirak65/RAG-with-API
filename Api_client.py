import os
import requests
import logging

Api_BASE = os.getenv('Api_BASE_URL', 'http://127.0.0.1:8080')
TIMEOUT = 240

logger = logging.getLogger(__name__)


def ask(context: str, question: str, model: str | None = None, system_prompt: str | None = None, timeout: int = TIMEOUT) -> str:
    """Call Api /ask with context + question. Returns answer string."""
    url = Api_BASE.rstrip('/') + '/ask'
    payload = {'context': context or '', 'question': question or ''}
    if model:
        payload['model'] = model
    if system_prompt:
        payload['system_prompt'] = system_prompt
    try:
        resp = requests.post(url, json=payload, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        return data.get('answer') or data.get('response') or ''
    except Exception:
        logger.exception('Api ask failed')
        raise


def ocr_from_bytes(image_bytes: bytes, timeout: int = TIMEOUT) -> str:
    """Call Api /ocr with image bytes. Returns extracted text."""
    url = Api_BASE.rstrip('/') + '/ocr'
    files = {'file': ('image.png', image_bytes, 'application/octet-stream')}
    try:
        resp = requests.post(url, files=files, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        return data.get('text') or data.get('ocr') or ''
    except Exception:
        logger.exception('Api ocr failed')
        raise


def qwen_from_bytes(image_bytes: bytes, prompt: str = "", model: str | None = None, timeout: int = TIMEOUT) -> str:
    """Call Api /qwen with image bytes + prompt. Returns model answer."""
    url = Api_BASE.rstrip('/') + '/qwen'
    files = {'file': ('image.png', image_bytes, 'application/octet-stream')}
    data = {'prompt': prompt or ''}
    if model:
        data['model'] = model
    try:
        resp = requests.post(url, files=files, data=data, timeout=timeout)
        resp.raise_for_status()
        return resp.json().get('answer', '')
    except Exception:
        logger.exception('Api qwen failed')
        raise