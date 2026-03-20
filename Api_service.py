from fastapi import FastAPI, File, UploadFile, HTTPException
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
import uvicorn
import io
import os
from PIL import Image
import ollama
import logging
import base64
import re
import easyocr
import numpy as np
import re  # ✅ เพิ่ม import re
import io
from PIL import Image
from pythainlp.util import normalize
from pythainlp.tokenize import word_tokenize
from pythainlp.spell import correct
app = FastAPI(title="Api Service (Ollama backend)")

logger = logging.getLogger(__name__)

def _clean_text(s: str) -> str:
    return (s or "").strip()
def get_env_int(key: str, default: int) -> int:
    try:
        return int(os.getenv(key, str(default)))
    except ValueError:
        return default

class AskRequest(BaseModel):
	context: Optional[str] = ""
	question: str
	model: Optional[str] = None
	system_prompt: Optional[str] = None
	options: Optional[Dict[str, Any]] = None
	# messages allows callers to provide full message sequences (ollama-style)
	messages: Optional[List[Dict[str, Any]]] = None


class ChatRequest(BaseModel):
	model: Optional[str] = None
	messages: List[Dict[str, Any]]
	options: Optional[Dict[str, Any]] = None


def _clean_text(s: str) -> str:
	return (s or "").strip()


@app.post("/ask")
async def ask_endpoint(req: AskRequest):
	model = req.model or os.getenv("Api_OLLAMA_MODEL", "qwen2.5:7b")
	# prefer provided system_prompt, else env default
	system_prompt = req.system_prompt or os.getenv("Api_SYSTEM_PROMPT", "You are a helpful assistant.")
	# options may contain temperature/num_predict/top_p etc.
	default_options = {"temperature": 0.2, "num_predict": int(os.getenv("Api_NUM_PREDICT", "600")), "top_p": 0.9}
	if req.options:
		default_options.update(req.options)

	# If caller provided full messages, use them directly (preserve caller intent)
	if req.messages:
		messages = req.messages
	else:
		full_prompt = f"Context:\n{_clean_text(req.context)}\n\nQuestion: {req.question}"
		messages = [
			{"role": "system", "content": system_prompt},
			{"role": "user", "content": full_prompt}
		]

	try:
		resp = ollama.chat(
			model=model,
			messages=messages,
			options=default_options
		)
		answer = resp.get("message", {}).get("content", "").strip()
		if not answer:
			raise RuntimeError("Empty response from Ollama")
		return {"answer": answer}
	except Exception as e:
		logger.exception("ask_endpoint failed")
		raise HTTPException(status_code=500, detail=f"LLM error: {e}")


@app.post("/chat")
async def chat_endpoint(req: ChatRequest):
	model = req.model or os.getenv("Api_OLLAMA_MODEL", "qwen2.5:7b")
	options = req.options or {"temperature": 0.7, "num_predict": int(os.getenv("Api_NUM_PREDICT", "600")), "top_p": 0.9}
	try:
		resp = ollama.chat(model=model, messages=req.messages, options=options)
		answer = resp.get("message", {}).get("content", "").strip()
		return {"answer": answer}
	except Exception as e:
		logger.exception("chat_endpoint failed")
		raise HTTPException(status_code=500, detail=f"LLM error: {e}")

@app.post("/ocr")
async def ocr_endpoint(file: UploadFile = File(...)):
    """OCR รูปภาพ: EasyOCR + PyThaiNLP + Qwen (ไม่ใช้ Google Vision/PaddleOCR)"""
    try:
        content = await file.read()
        
        # === ใช้ EasyOCR + PyThaiNLP + Qwen ===
        # แปลง bytes → PIL Image → numpy array
        image = Image.open(io.BytesIO(content)).convert('RGB')
        img_np = np.array(image)
        
        # Lazy load EasyOCR reader
        if not hasattr(ocr_endpoint, '_easyocr_reader'):
            logger.info("📥 กำลังโหลด EasyOCR models (ครั้งแรกอาจช้า)...")
            ocr_endpoint._easyocr_reader = easyocr.Reader(
                ['th', 'en'], 
                gpu=False,              # ใช้ CPU
                verbose=False,          # ปิด log
                download_enabled=True,  # โหลดโมเดลอัตโนมัติ
                recog_network='standard' # ใช้โมเดลมาตรฐาน
            )
            logger.info("✅ EasyOCR models โหลดเสร็จ")
        
        reader = ocr_endpoint._easyocr_reader
        
        # OCR ด้วย EasyOCR
        result = reader.readtext(
            img_np, 
            detail=0,              # เอาเฉพาะข้อความ (ไม่เอา bbox)
            paragraph=True,        # จัดกลุ่มเป็นย่อหน้า
            min_size=10,           # ขนาดตัวอักษรขั้นต่ำ
            text_threshold=0.5,    # threshold การตรวจจับข้อความ
            low_text=0.4,          # threshold ขั้นต่ำ
            height_ths=0.5,        # ความสูงขั้นต่ำ
            width_ths=0.5,         # ความกว้างขั้นต่ำ
            add_margin=0.1         # margin รอบข้อความ
        )
        
        raw_text = " ".join(result) if result else ""
        
        if not raw_text or len(raw_text.strip()) < 5:
            logger.warning("⚠️ EasyOCR ได้ข้อความน้อยเกินไป")
            return {"text": ""}
        
        # ✅ PyThaiNLP Post-processing
        # 1. normalize: แก้สระลอย วรรณยุกต์ผิดตำแหน่ง
        text_normalized = normalize(raw_text)
        
        # 2. แก้คำผิดเบื้องต้นด้วย PyThaiNLP spell.correct
        tokens = word_tokenize(text_normalized, keep_whitespace=True)
        corrected_tokens = []
        for token in tokens:
            if token.strip() and re.search(r'[\u0E00-\u0E7F]', token):
                if len(token.strip()) >= 2:
                    fixed = correct(token)
                    corrected_tokens.append(fixed if fixed else token)
                else:
                    corrected_tokens.append(token)
            else:
                corrected_tokens.append(token)
        
        text_pythainlp = "".join(corrected_tokens)
        
        # ✅ Qwen Correction (แบบง่าย)
        def correct_ocr_with_qwen_simple(ocr_text):
            try:
                import ollama
                if len(ocr_text.strip()) < 10: 
                    return ocr_text
                prompt = f"""คุณคือผู้แก้ไขข้อความจาก OCR ที่เชี่ยวชาญภาษาไทยและพจนานุกรมไทย

หน้าที่: แก้ไขคำผิดจาก OCR ให้ถูกต้องตามหลักพจนานุกรมไทย

กฎ (ต้องปฏิบัติตามอย่างเคร่งครัด):
1. แก้เฉพาะคำที่สะกดผิด หรือวรรณยุกต์ผิดตำแหน่ง
2. อ้างอิงการสะกดคำจากพจนานุกรมไทย (ราชบัณฑิตยสถาน)
3. ห้ามเพิ่มเนื้อหาใหม่ที่ไม่อยู่ในข้อความต้นฉบับ
4. ห้ามลบเนื้อหาที่มีอยู่ เว้นแต่เป็นขยะชัดเจน (เช่น ###, |||, ___, ***, :::)
5. ห้ามอธิบาย หรือเพิ่มข้อความใดๆ นอกเหนือจากข้อความที่แก้ไข
6. ห้ามขึ้นต้นด้วย "ข้อความที่แก้ไขแล้ว:", "นี่คือข้อความ:", "Corrected:" หรือคำคล้ายกัน
7. output ต้องมีเฉพาะข้อความที่แก้ไขแล้ว เท่านั้น (ไม่มีคำนำหรือคำสรุป)
8. รักษาลำดับเนื้อหาเดิมไว้ทั้งหมด
9. รักษาชื่อเฉพาะ ผลิตภัณฑ์ ตัวเลข วันที่ รหัส URL ไว้ตามต้นฉบับ
10. คำภาษาอังกฤษที่ถูกต้อง → ไม่ต้องแก้ (เช่น JPEG, API, SDK, PNG)
11. หากข้อความอ่านออกอยู่แล้ว → คืนค่าเดิมโดยไม่ต้องแก้

ตัวอย่างคำผิดที่พบบ่อยใน OCR และวิธีแก้:
❌ "จอยท์" → ✅ "จอยต์" (ตามพจนานุกรม)
❌ "รูปภาพ" → ✅ "รูปภาพ" (ถ้าวรรณยุกต์ผิด)
❌ "ข้อมุล" → ✅ "ข้อมูล"
❌ "ถุก" → ✅ "ถูก"
❌ "ผุ้ใช้" → ✅ "ผู้ใช้"
❌ "ทำงำน" → ✅ "ทำงาน"
❌ "เรื่่อง" → ✅ "เรื่อง"
❌ "มำ" → ✅ "มา"
❌ "เเ" → ✅ "แ"
❌ "jpeg" → ✅ "JPEG" (คำเทคนิคคงรูปแบบเดิม)
❌ "jpg" → ✅ "JPG" หรือ "JPEG"
❌ "photograali" → ✅ "photographic"
❌ "cxuert" → ✅ "expert"

ข้อความจาก OCR ที่ต้องแก้ไข:
{ocr_text}

ตอบเฉพาะข้อความที่แก้ไขแล้ว (ไม่มีคำนำหรือคำสรุป):"""
                resp = ollama.chat(
                    model="qwen2.5vl:3b", 
                    messages=[{"role": "user", "content": prompt}], 
                    options={"temperature": 0.1, "num_predict": 500}
                )
                return resp.get("message", {}).get("content", "").strip() or ocr_text
            except Exception as qwen_err:
                logger.warning(f"⚠️ Qwen correction error: {qwen_err}")
                return ocr_text
        
        final_text = correct_ocr_with_qwen_simple(text_pythainlp)
        text = _clean_text(final_text) if final_text else ""  # ✅ ใช้ clean_text (ไม่มี underscore)
        
        if text and len(text) > 5:
            logger.info(f"✅ OCR จาก EasyOCR สำเร็จ ({len(text)} ตัวอักษร)")
            return {"text": text}
        else:
            logger.warning("⚠️ EasyOCR ได้ข้อความน้อยเกินไป")
            return {"text": ""}
            
    except Exception as e:
        logger.exception(f"❌ ocr_endpoint failed: {e}")
        from fastapi import HTTPException
        raise HTTPException(status_code=500, detail=f"OCR error: {str(e)}")
    
@app.post("/qwen")
async def qwen_endpoint(
    file: UploadFile = File(...),
    prompt: Optional[str] = "",
    model: Optional[str] = None,
    options: Optional[Dict[str, Any]] = None
):
    model = model or os.getenv("Api_QWEN_MODEL", "qwen2.5vl:3b")
    opts = {
        "temperature": 0.1, # ลดความมั่วในการวิเคราะห์ภาพ
        "num_predict": get_env_int("Api_NUM_PREDICT", 512),
        "num_ctx": 2048,
        "top_p": 0.9
    }
    if options:
        opts.update(options)

    try:
        content = await file.read()

        # ✅ แปลงเป็น base64 (สำคัญ)
        image_b64 = base64.b64encode(content).decode("utf-8")

        messages = [{
            "role": "user",
            "content": prompt or "Describe the image.",
            "images": [image_b64]
        }]

        resp = ollama.chat(
            model=model,
            messages=messages,
            options=opts
        )

        answer = resp.get("message", {}).get("content", "").strip()
        return {"answer": answer}

    except Exception as e:
        logger.exception("qwen_endpoint failed")
        raise HTTPException(status_code=500, detail=f"qwen error: {e}")


@app.get("/health")
async def health():
	"""Simple health check for uptime / readiness."""
	return {"status": "ok"}


if __name__ == "__main__":
	uvicorn.run("mini.Api_service:app", host=os.getenv("Api_HOST", "127.0.0.1"), port=int(os.getenv("Api_PORT", "8080")), reload=False)

