import os
import faiss
import pickle
from docling.document_converter import DocumentConverter
from docling.datamodel.pipeline_options import PdfPipelineOptions, EasyOcrOptions
from docling.document_converter import PdfFormatOption, InputFormat
from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend
import numpy as np
import re
import time
import logging
from datetime import datetime
from sentence_transformers import SentenceTransformer
from flask import Flask, request
from linebot.v3.messaging import (
    Configuration, ApiClient, MessagingApi,
    ReplyMessageRequest, TextMessage, QuickReply, QuickReplyItem, MessageAction, MessagingApiBlob
)
from linebot.v3.webhooks import (
    CallbackRequest, MessageEvent, StickerMessageContent, ImageMessageContent
)
from deep_translator import GoogleTranslator
from concurrent.futures import ThreadPoolExecutor
import threading
import ollama
import sqlite3
from io import BytesIO
from PIL import Image ,ImageEnhance, ImageFilter
import hashlib
import io
from dotenv import load_dotenv
from pythainlp.util import normalize
from pythainlp.tokenize import word_tokenize
from pythainlp.spell import correct
import easyocr
import cv2
    
import numpy as np
# ---------------- OCR SETUP ----------------
from collections import deque
try:
    from mini import Api_client
except Exception:
    try:
        import Api_client
    except Exception:
        Api_client = None
        logging.warning("⚠️ Api client not available")

# ---------------- DEDUPLICATION CACHE ----------------
processed_events = deque(maxlen=1000)
processed_events_lock = threading.Lock()
load_dotenv()

# ---------------- CONFIG ----------------
# 🔒 ใช้ os.environ แทน os.getenv เพื่อบังคับให้ตั้งค่า (ปลอดภัยกว่า)
try:
    LINE_CHANNEL_ACCESS_TOKEN = os.getenv("LINE_CHANNEL_ACCESS_TOKEN")
    LINE_CHANNEL_SECRET = os.getenv("LINE_CHANNEL_SECRET")
except KeyError:
    logging.critical("❌ ต้องตั้งค่า LINE_CHANNEL_ACCESS_TOKEN และ LINE_CHANNEL_SECRET ใน Environment Variable!")
    exit(1)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PDF_FILE = os.path.join(BASE_DIR, "Using_Platform_Botnoi.pdf")
INDEX_FILE = os.path.join(BASE_DIR, "Using_Platform_Botnoi.index")
DATA_FILE = os.path.join(BASE_DIR, "Using_Platform_Botnoi.pkl")

EMBEDDING_MODEL = "intfloat/multilingual-e5-base"
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
GENERAL_MODEL = OLLAMA_MODEL
MAX_LINE_CHARS = 1500

os.makedirs(os.path.dirname(PDF_FILE), exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# ---------------- USER STATE ----------------
class UserState:
    def __init__(self):
        self.history = []
        self.last_bot_message = None
        self.ollama_cache = {}
        self.last_request_id = 0
        self.conversation_memory = []
        self.lock = threading.Lock()

users = {}
users_lock = threading.Lock()

def get_user_state(user_id):
    with users_lock:
        if user_id not in users:
            users[user_id] = UserState()
        return users[user_id]

# ---------------- DATABASE INIT ----------------
def init_db():
    conn = sqlite3.connect('botnoi_data2.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id TEXT,
        timestamp TEXT,
        role TEXT, 
        message TEXT
    )''')
    
    c.execute("PRAGMA table_info(history)")
    columns = [column[1] for column in c.fetchall()]
    if 'role' not in columns:
        logging.info("🔧 Adding 'role' column to history table...")
        c.execute("ALTER TABLE history ADD COLUMN role TEXT DEFAULT 'Bot'")
        
    conn.commit()
    conn.close()

def add_to_history(user_id, message, role):
    try:
        conn = sqlite3.connect('botnoi_data2.db')
        c = conn.cursor()
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        c.execute("INSERT INTO history (user_id, timestamp, role, message) VALUES (?, ?, ?, ?)",
                  (user_id, ts, role, message))
        conn.commit()
    except Exception as e:
        print(f"Error saving to DB: {e}")
    finally:
        conn.close()

def get_user_history(user_id, limit=10):
    conn = sqlite3.connect('botnoi_data2.db')
    c = conn.cursor()
    c.execute("""
        SELECT role, message, timestamp FROM (
            SELECT role, message, timestamp FROM history 
            WHERE user_id = ? 
            ORDER BY timestamp DESC LIMIT ?
        ) ORDER BY timestamp ASC
    """, (user_id, limit))
    
    rows = c.fetchall()
    conn.close()
    
    return [
        {
            "role": row[0], 
            "message": row[1], 
            "time": row[2]
        } for row in rows
    ]

def clear_user_data(user_id):
    conn = sqlite3.connect('botnoi_data2.db')
    c = conn.cursor()
    c.execute("DELETE FROM history WHERE user_id = ?", (user_id,))
    conn.commit()
    conn.close()

# ---------------- TEXT PROCESSING ----------------
def clean_text(text):
    if not text: return ""
    cleaned = re.sub(r'[^\u0E00-\u0E7Fa-zA-Z0-9\s.,!?()/-:;"\'\n\r]', '', text)
    cleaned = re.sub(r'\s+', ' ', cleaned)
    return cleaned.strip()

def split_long_text(text, max_chars=1500):
    """แบ่งข้อความโดยไม่ตัดกลางคำ"""
    if len(text) <= max_chars:
        return [text]
    
    parts = []
    start = 0
    
    while start < len(text):
        end = start + max_chars
        
        # หาจุดตัดที่ช่องว่างก่อนถึงตำแหน่ง end
        if end < len(text):
            # ย้อนหลังหาช่องว่าง
            space_pos = text.rfind(' ', start, end)
            if space_pos != -1 and space_pos > start:
                end = space_pos
        
        parts.append(text[start:end].strip())
        start = end
    
    # ลบส่วนว่างเปล่า
    return [p for p in parts if p]

def smart_chunk_text(text, chunk_size=300, overlap=80):
    """✅ แบ่งข้อความตามประโยค ไม่ตัดกลางความหมาย"""
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    chunks = []
    current_chunk = []
    current_length = 0
    
    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        sent_len = len(sent.split())
        
        if current_length + sent_len > chunk_size and current_chunk:
            chunks.append(" ".join(current_chunk))
            overlap_sentences = current_chunk[-3:] if len(current_chunk) >= 3 else current_chunk
            current_chunk = overlap_sentences
            current_length = sum(len(s.split()) for s in current_chunk)
        
        current_chunk.append(sent)
        current_length += sent_len
    
    if current_chunk:
        chunks.append(" ".join(current_chunk))
    
    return [c.strip() for c in chunks if len(c.strip()) >= 20]


def mega_ocr_cleaner(text):
    if not text: 
        return ""

    # --- ขั้นตอนที่ 1: จัดการอักขระพื้นฐาน (ใช้ของเดิมผสม normalize) ---
    # normalize จะช่วยแก้พวกสระลอย วรรณยุกต์วางผิดลำดับได้เป๊ะมาก
    text = normalize(text)
    
    # แก้ปัญหา "เ" + "เ" เป็น "แ" (Broad Fix ยังจำเป็นอยู่)
    text = text.replace('เเ', 'แ')

    # --- ขั้นตอนที่ 2: ใช้ Regex ของคุณสมานแผลตัวอักษรก่อน ---
    text = re.sub(r'([ิีึืุูํ่้๊๋])\1+', r'\1', text) 
    text = re.sub(r'\s+([ิีึืุูํ่้๊๋าำ])', r'\1', text)
    text = re.sub(r'([ก-์])\s(?=[ก-์])', r'\1', text) # รวมอักษรไทยที่แตก
    text = re.sub(r'ํ\s*า', 'ำ', text)

    # --- ขั้นตอนที่ 3: ใช้ PyThaiNLP จัดการเรื่องคำผิด/คำเกิน (หัวใจใหม่) ---
    # ตัดคำออกเป็น List เพื่อตรวจสอบรายคำ
    tokens = word_tokenize(text, keep_whitespace=True)
    processed_tokens = []
    
    for word in tokens:
        # ถ้าไม่ใช่ช่องว่าง และเป็นภาษาไทย
        if word.strip() and re.search(r'[ก-ฮ]', word):
            # 1. แก้คำผิดเบื้องต้น (เช่น 'ทเบี ยน' -> 'ทะเบียน')
            # หมายเหตุ: correct() จะทำงานได้ดีกับคำที่สะกดเพี้ยนเล็กน้อย
            fixed_word = correct(word)
            processed_tokens.append(fixed_word)
        else:
            processed_tokens.append(word)
            
    text = "".join(processed_tokens)

    # --- ขั้นตอนที่ 4: จัดการตัวเลขและสัญลักษณ์ (Logic เดิมของคุณ) ---
    text = re.sub(r'(\d)\s+(\d)', r'\1\2', text)
    text = re.sub(r'(?<=\d)[Oo](?=\d)|(?<=\d)[Oo]|[Oo](?=\d)', '0', text)
    text = re.sub(r'(?<=\d)[Ss]|[Ss](?=\d)', '5', text)
    
    # ลบขยะ Layout
    text = re.sub(r'[|\|—_=\-]{2,}', ' ', text)
    text = re.sub(r'\.{3,}', ' ', text)

    # --- ขั้นตอนที่ 5: จัดระเบียบช่องว่างสุดท้าย ---
    # คืนพื้นที่ให้ตัวเลข
    text = re.sub(r'(\d+)', r' \1 ', text)
    # ลบ Space ซ้ำซ้อน
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

def correct_ocr_with_qwen(ocr_text):
    """✅ ใช้ Qwen2.5-VL:3b แก้คำผิดจาก OCR โดยไม่แต่งเติมเนื้อหา"""
    #ส่วนใหญ๋มันจะตอบเป็นภาษาอังกฤษทั้งหมดตามรูปภาพ ดังนั้นแก้โดยใช้ deeptranslate แปลคำตอบเป็นภาษาไทยอย่างเดียว
    try:
        if not ocr_text or len(ocr_text.strip()) < 5:  # ✅ ลดจาก 10 → 5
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

        logging.info("📡 ส่งข้อความให้ Qwen correction...")
        response = ollama.chat(
            model="qwen2.5vl:3b",
            messages=[{"role": "user", "content": prompt}],
            options={
                "temperature": 0.1,
                "top_p": 0.9,
                "num_predict": 1000,
                "num_ctx": 4096,
                "repeat_penalty": 1.2
            }
        )
        
        corrected_text = response.get("message", {}).get("content", "").strip()
        logging.info(f"✅ Qwen ตอบกลับ | ความยาว: {len(corrected_text)} ตัวอักษร")
        
        # ลบคำนำที่อาจหลุดมา
        patterns = [
            r'^ข้อความที่แก้ไขแล้ว[:\s]*', r'^นี่คือข้อความ[:\s]*',
            r'^Corrected text[:\s]*', r'^Here is the text[:\s]*',
            r'^ผลลัพธ์[:\s]*', r'^แก้ไขเป็น[:\s]*', r'^-\s*', r'^\"\s*', r'\s*\"$',
        ]
        for pattern in patterns:
            corrected_text = re.sub(pattern, '', corrected_text, flags=re.IGNORECASE)
        
        corrected_text = corrected_text.strip()
        
        # ✅ ลดเงื่อนไขจาก 0.5 → 0.3 (ยอมรับข้อความที่สั้นกว่า)
        if corrected_text and len(corrected_text) >= len(ocr_text) * 0.3:
            return corrected_text
        else:
            logging.warning(f"⚠️ Qwen ได้ข้อความน้อย ({len(corrected_text)}) → ใช้ข้อความเดิม")
            return ocr_text
            
    except Exception as e:
        logging.error(f"❌ Qwen Error: {e}", exc_info=True)
        return ocr_text  # Fallback
def enhance_image_for_ocr(image):
    """✅ เพิ่มความคมชัดของภาพก่อน OCR"""

    img_np = np.array(image.convert('RGB'))
    
    # 1. แปลงเป็น grayscale
    img_gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    
    # 2. CLAHE (Contrast Limited Adaptive Histogram Equalization)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    img_clahe = clahe.apply(img_gray)
    
    # 3. Gaussian blur เพื่อลด noise
    img_blur = cv2.GaussianBlur(img_clahe, (3, 3), 0)
    
    # 4. Unsharp mask เพื่อเพิ่มความคมชัด
    blurred = cv2.GaussianBlur(img_blur, (0, 0), 2)
    img_sharpened = cv2.addWeighted(img_blur, 1 + 1.5, blurred, -1.5, 0)
    
    # 5. Adaptive threshold (สำคัญสำหรับข้อความ)
    img_thresh = cv2.adaptiveThreshold(
        img_sharpened, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11, 2
    )
    
    # 6. Morphological operations (เชื่อมตัวอักษรที่ขาด)
    kernel = np.ones((2, 2), np.uint8)
    img_morph = cv2.morphologyEx(img_thresh, cv2.MORPH_CLOSE, kernel, iterations=1)
    
    # 7. Denoising
    img_denoise = cv2.fastNlMeansDenoising(img_morph, None, 10, 7, 21)
    
    # แปลงกลับเป็น RGB สำหรับ OCR
    img_enhanced = cv2.cvtColor(img_denoise, cv2.COLOR_GRAY2RGB)
    
    return Image.fromarray(img_enhanced)


def extract_text_from_image_pil(image):
    """
    ✅ ดึงข้อความจากรูปภาพแบบ 3 ชั้น:
    ชั้น 1: Api Service (OCR)
    ชั้น 2: EasyOCR + Image Enhancement + PyThaiNLP
    ชั้น 3: Qwen แก้คำผิดจาก OCR (ไม่แต่งเติม)
    """
    try:
        # ✅ เพิ่ม: Enhance ภาพก่อน OCR
        logging.info("🔧 กำลังปรับปรุงคุณภาพภาพ...")
        image_enhanced = enhance_image_for_ocr(image)
        
        img_byte_arr = io.BytesIO()
        image_enhanced.save(img_byte_arr, format='PNG')
        img_bytes = img_byte_arr.getvalue()
    except Exception as e:
        logging.error(f"❌ แปลงรูปภาพเป็น bytes ล้มเหลว: {e}")
        return ""
    
    # === ชั้นที่ 1: ใช้ Api Service ===
    if Api_client is not None:
        try:
            logging.info("🔍 ชั้นที่ 1: ใช้ Api Service สำหรับ OCR...")
            text = Api_client.ocr_from_bytes(img_bytes)
            cleaned = mega_ocr_cleaner(text).strip() if text else ""
            if cleaned and len(cleaned) > 5:
                logging.info(f"✅ OCR จาก Api สำเร็จ ({len(cleaned)} ตัวอักษร)")
                
                # ✅ ใช้ Qwen แก้คำผิด
                if 'correct_ocr_with_qwen' in globals():
                    corrected = correct_ocr_with_qwen(cleaned)
                    if corrected and len(corrected) > 5:
                        logging.info(f"✅ Qwen แก้คำผิดสำเร็จ ({len(corrected)} ตัวอักษร)")
                        return corrected
                
                return cleaned
        except Exception as e:
            logging.warning(f"⚠️ Api OCR ล้มเหลว: {e}")
    
    # === ชั้นที่ 2: EasyOCR + PyThaiNLP ===
    try:
        logging.info("🔍 ชั้นที่ 2: ใช้ EasyOCR สำหรับรูปภาพ...")
        
        # Lazy load EasyOCR reader
        if not hasattr(extract_text_from_image_pil, '_easyocr_reader'):
            logging.info("📥 กำลังโหลด EasyOCR models...")
            extract_text_from_image_pil._easyocr_reader = easyocr.Reader(
                ['th', 'en'], 
                gpu=False,
                verbose=False,
                download_enabled=True
            )
            logging.info("✅ EasyOCR models โหลดเสร็จ")
        
        reader = extract_text_from_image_pil._easyocr_reader
        img_np = np.array(image_enhanced.convert('RGB'))
        
        # OCR ด้วย EasyOCR
        result = reader.readtext(
            img_np, 
            detail=0, 
            paragraph=True,
            min_size=10,
            text_threshold=0.5,
            low_text=0.4
        )
        
        raw_text = " ".join(result) if result else ""
        
        if not raw_text or len(raw_text.strip()) < 5:
            logging.warning("⚠️ EasyOCR ได้ข้อความน้อยเกินไป")
            return ""
        
        # === PyThaiNLP Post-processing ===
        text_normalized = normalize(raw_text)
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
        cleaned = mega_ocr_cleaner(text_pythainlp).strip()
        
        if cleaned and len(cleaned) > 5:
            logging.info(f"✅ EasyOCR + PyThaiNLP สำเร็จ ({len(cleaned)} ตัวอักษร)")
            
            # === ชั้นที่ 3: ใช้ Qwen แก้คำผิด ===
            if 'correct_ocr_with_qwen' in globals():
                try:
                    corrected = correct_ocr_with_qwen(cleaned)
                    if corrected and len(corrected) > 5:
                        logging.info(f"✅ Qwen แก้คำผิดสำเร็จ ({len(corrected)} ตัวอักษร)")
                        return corrected
                    else:
                        logging.warning("⚠️ Qwen ได้ข้อความน้อย → ใช้ข้อความจาก PyThaiNLP")
                except Exception as qwen_err:
                    logging.warning(f"⚠️ Qwen correction error: {qwen_err}")
            
            return cleaned
        else:
            logging.warning("⚠️ ข้อความหลัง PyThaiNLP น้อยเกินไป")
            return raw_text if raw_text and len(raw_text.strip()) >= 5 else ""
            
    except Exception as e:
        logging.error(f"🔍 EasyOCR Error: {e}", exc_info=True)
        return ""
# ---------------- PDF + FAISS ----------------
def build_faiss_index(pdf_path, chunk_size=300, overlap=80):
    global embedder
    if 'embedder' not in globals() or embedder is None:
        logging.info("🔄 Initializing embedder on-demand...")
        try:
            embedder = SentenceTransformer(EMBEDDING_MODEL, local_files_only=True)
        except:
            embedder = SentenceTransformer(EMBEDDING_MODEL)
    
    logging.info("📄 กำลังสร้าง FAISS index ด้วย Docling...")
    if not os.path.exists(pdf_path):
        logging.error("❌ ไม่พบไฟล์ PDF")
        return None, [], np.array([]), []
    
    chunks, metadata = [], []
    try:
        pipeline_options = PdfPipelineOptions()
        pipeline_options.do_ocr = True
        pipeline_options.do_table_structure = False
        
        try:
            pipeline_options.accelerator_options.device = "cpu"
            pipeline_options.accelerator_options.num_threads = 2
        except AttributeError:
            pass
        
        converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(
                    pipeline_options=pipeline_options,
                    backend=PyPdfiumDocumentBackend
                )
            }
        )
        
        result = converter.convert(pdf_path)
        markdown_text = result.document.export_to_markdown()
        
        if markdown_text.strip():
            clean_md = clean_text(markdown_text)
            # ✅ ใช้ smart chunking แทนการแบ่งตามคำ
            sub_chunks = smart_chunk_text(clean_md, chunk_size, overlap)
            for chunk in sub_chunks:
                chunks.append(chunk)
                metadata.append({'page': 1})
                
    except Exception as e:
        logging.error(f"❌ Docling Error: {e}")
        return None, [], np.array([]), []
    
    if not chunks:
        logging.error("❌ ไม่สามารถดึงข้อความจาก PDF ได้เลย")
        return None, [], np.array([]), []
    
    # ✅ เพิ่ม prefix สำหรับ E5 model
    embeddings = embedder.encode(
        ["passage: " + chunk for chunk in chunks], 
        normalize_embeddings=True
    )
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings.astype(np.float32))
    faiss.write_index(index, INDEX_FILE)
    with open(DATA_FILE, "wb") as f:
        pickle.dump((chunks, embeddings, metadata), f)
    logging.info(f"✅ สร้าง index ด้วย Docling สำเร็จ ({len(chunks)} chunks)")
    return index, chunks, embeddings, metadata

index = None
texts = []
embeddings = np.array([])
chunk_metadata = []

if not os.path.exists(PDF_FILE):
    logging.error(f"❌ ไม่พบไฟล์ PDF: {PDF_FILE}")
else:
    if os.path.exists(INDEX_FILE) and os.path.exists(DATA_FILE):
        try:
            index = faiss.read_index(INDEX_FILE)
            with open(DATA_FILE, "rb") as f:
                data = pickle.load(f)
            if isinstance(data, tuple) and len(data) == 3:
                texts, embeddings, chunk_metadata = data
            else:
                texts, embeddings = data
                chunk_metadata = [{'page': 1}] * len(texts)
            embeddings = embeddings.astype(np.float32)
            logging.info("✅ โหลด FAISS index สำเร็จ")
        except Exception as e:
            logging.warning(f"⚠️ โหลด Index พัง กำลังสร้างใหม่...: {e}")
            index, texts, embeddings, chunk_metadata = build_faiss_index(PDF_FILE)
    else:
        index, texts, embeddings, chunk_metadata = build_faiss_index(PDF_FILE)

# ---------------- EMBEDDING WITH E5 PREFIX ----------------
query_embedding_cache = {}
def normalize_query(q: str):
    q = q.lower().strip()
    q = re.sub(r"\s+", " ", q)
    return q[:200]

def get_embedding_cached(text: str):
    key = normalize_query(text)
    if key in query_embedding_cache:
        return query_embedding_cache[key]
    emb = embedder.encode([text], convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)
    query_embedding_cache[key] = emb
    return emb

def retrieve_context(query, top_k=2, min_similarity=0.6):
    """
    ค้นหาข้อมูลจาก PDF
    - คำถามสั้น (< 20 ตัวอักษร): ใช้ 1 chunk (เร็วขึ้น)
    - คำถามยาว: ใช้ 2-3 chunks (ความแม่นยำสูง)
    """
    if not index: 
        return "", "", 0.0
    
    try:
        # ปรับ top_k ตามความยาวคำถาม (คำถามสั้นใช้ข้อมูลน้อยลง → เร็วขึ้น)
        if len(query.strip()) < 20 and top_k > 1:
            top_k = 1
            logging.debug("🔍 คำถามสั้น → ใช้ 1 chunk")
        
        q_emb = get_embedding_cached(query.strip())
        D, I = index.search(q_emb, min(top_k * 3, index.ntotal))
        # D: ระยะห่าง (similarity), I: ดัชนีของ chunks ที่ค้นพบ
        results, meta, similarities = [], [], []
        seen_texts = set()
        
        for dist, idx in zip(D[0], I[0]):
            if idx < 0 or idx >= len(texts): continue
            sim = dist
            if sim < min_similarity: continue
            if texts[idx] in seen_texts: continue
            seen_texts.add(texts[idx])
            
            # ตรวจสอบคำร่วม (ป้องกันการดึงข้อมูลไม่เกี่ยวข้อง)
            query_words = set(query.lower().split()[:3])
            chunk_words = set(texts[idx].lower().split())
            if len(query_words) > 0 and len(query_words & chunk_words) == 0:
                continue
            
            results.append(texts[idx])
            meta.append(chunk_metadata[idx]) #ตรงนี้คือ Document Metadata
            similarities.append(sim)
            if len(results) >= top_k: break
            
        if not results: 
            return "", "", 0.0
        
        max_similarity = max(similarities) if similarities else 0.0
        context_with_citation = "\n\n".join(f"[หน้า {m.get('page', '?')}] {txt}" for txt, m in zip(results, meta))
        context_clean = "\n\n".join(f"{txt}" for txt, m in zip(results, meta))
        
        logging.debug(f"✅ ดึงข้อมูล {len(results)} chunks | similarity: {max_similarity:.3f}")
        return context_with_citation, context_clean, max_similarity
        
    except Exception as e:
        logging.error(f"🔍 PDF error: {e}")
        return "", "", 0.0

# ---------------- MODELS ----------------
try:
    embedder = SentenceTransformer(EMBEDDING_MODEL, local_files_only=True)
    logging.info("✅ Embedding model loaded (Offline Mode)")
except Exception as e:
    logging.warning(f"⚠️ Local model not found, trying to connect... {e}")
    embedder = SentenceTransformer(EMBEDDING_MODEL)

executor = ThreadPoolExecutor(max_workers=6)

# ---------------- LANGUAGE ----------------
LANG_BUTTONS = {
    "th": ("🇹🇭 ไทย", "th"),
    "en": ("🇺🇸 อังกฤษ", "en"),
    "jp": ("🇯🇵 ญี่ปุ่น", "ja"),
    "cn": ("🇨🇳 จีน", "zh-CN"),
    "kr": ("🇰🇷 เกาหลี", "ko"),
    "fr": ("🇫🇷 ฝรั่งเศส", "fr"),
    "de": ("🇩🇪 เยอรมัน", "de"),
    "vi": ("🇻🇳 เวียดนาม", "vi"),
}

QUICK_REPLY_ITEMS = QuickReply(items=[
    QuickReplyItem(action=MessageAction(label=label, text=f"/{code}_last")) 
    for code, (label, _) in LANG_BUTTONS.items()
] + [
    QuickReplyItem(action=MessageAction(label="🔄 แปลทุกภาษา", text="/translate_all")),
])

# ---------------- qwen IMAGE ANALYSIS ----------------
def analyze_image_with_qwen(image: Image.Image):
    #ส่วนใหญ๋มันจะตอบเป็นภาษาอังกฤษทั้งหมดตามรูปภาพ ดังนั้นแก้โดยใช้ deeptranslate แปลคำตอบเป็นภาษาไทยอย่างเดียว 
    #เพราะโมเดล qwen2.5vl:3b มีขนาดค่อนข้างเล็กและไม่มีความสามารถในการรักษาบริบทภาษาไทยได้ดีเท่ารุ่นใหญ่ๆ
    try:
        max_size = (768, 768)
        image.thumbnail(max_size, Image.LANCZOS)
        buffered = BytesIO()
        image.save(buffered, format="PNG")
        img_bytes = buffered.getvalue()

        prompt = """คุณคือผู้ช่วยวิเคราะห์ภาพที่แม่นยำของคนไทย ให้ตอบเป็นภาษาไทย 100% เสมอ ตามกฎต่อไปนี้:

กฎการใช้ภาษา (ต้องปฏิบัติตามอย่างเคร่งครัด):
1. ตอบทุกอย่างเป็นภาษาไทย 100% ไม่มีข้อยกเว้นสำหรับประโยคหรือย่อหน้า
2. สำหรับข้อความในรูปภาพที่เป็นภาษาอังกฤษ:
   • ให้คงคำภาษาอังกฤษไว้ตามต้นฉบับ (ไม่แปล)
   • แต่ต้องอธิบาย/ขยายความเป็นภาษาไทยรอบๆ คำนั้น
   • ตัวอย่าง: 
        ❌ ผิด: "This is a 'Login' button"
        ✅ ถูก: "นี่คือปุ่ม 'Login' สำหรับเข้าสู่ระบบ"
3. คำเฉพาะที่ต้องคงเป็นภาษาอังกฤษ:
   • ชื่อผลิตภัณฑ์: Botnoi Voice, LINE, Google
   • ชื่อปุ่ม/เมนูในแอป: "Submit", "Cancel", "Settings"
   • คำศัพท์เทคนิคที่ไม่มีการแปลมาตรฐาน: API, SDK, QR code
   • ชื่อไฟล์: screenshot.png, config.json
4. ห้ามแปลคำเฉพาะที่ไม่มีการแปลมาตรฐาน:
   • ❌ ผิด: "ปุ่ม 'ส่ง'" (เมื่อในรูปเขียนว่า "Submit")
   • ✅ ถูก: "ปุ่ม 'Submit' สำหรับส่งข้อมูล"
5. ห้ามเดาเนื้อหาที่ไม่เห็นในภาพ หรือสร้างข้อมูลที่ไม่มีอยู่จริง

แนวทางการวิเคราะห์:
1. อธิบายสิ่งที่เห็นในภาพตามลำดับจากบนลงล่าง ซ้ายไปขวา
2. ระบุวัตถุหลัก ข้อความที่ปรากฏ และบริบทของภาพ
3. หากเห็นข้อความภาษาอังกฤษ → ให้คงคำนั้นไว้ + อธิบายเป็นไทย
4. ตอบให้กระชับ ไม่เกิน 3 ย่อหน้า
5. ใช้ภาษาไทยสุภาพ ชัดเจน เป็นธรรมชาติ

ตัวอย่างการตอบที่ถูกต้อง:
✅ "ในภาพนี้เป็นหน้าจอแอปพลิเคชันมีปุ่ม 'Login' สีน้ำเงินอยู่ตรงกลาง ด้านล่างมีลิงก์ 'Forgot password?' สีเทา และข้อความ 'Don't have an account? Sign up' อยู่ด้านล่างสุด"
✅ "ภาพแสดงสมาร์ทโฟนวางอยู่บนโต๊ะไม้ มีหน้าจอแสดงแผนที่จาก Google Maps พร้อมจุดหมายปลายทางที่เขียนว่า 'Home'"
✅ "นี่คือใบเสร็จจากร้านกาแฟ มีโลโก้ 'Starbucks' ด้านบน รายการสินค้า: 'Iced Americano 120 THB' และ 'Croissant 65 THB' รวมเป็นเงิน 185 บาท"

ตัวอย่างการตอบที่ผิด:
❌ "This is a login screen with a blue 'Login' button." (ตอบภาษาอังกฤษ)
❌ "นี่คือปุ่ม 'เข้าสู่ระบบ'" (แปลคำว่า "Login" ซึ่งควรคงไว้)
❌ "ในภาพมีคนยิ้มอย่างมีความสุข" (เดาอารมณ์)"""
        if Api_client is not None:
            return Api_client.qwen_from_bytes(
                img_bytes, 
                prompt=prompt, 
                model=os.getenv('Api_QWEN_MODEL', 'qwen2.5vl:3b')
            )
        else:
            response = ollama.chat(
                model="qwen2.5vl:3b",
                messages=[{"role": "user", "content": prompt, "images": [img_bytes]}],
                options={"temperature": 0.1, "top_p": 0.9, "num_predict": 512, "num_thread": 6, "num_gpu_layers": 35, "repeat_penalty": 1.1},
                keep_alive="10m"
            )
            return response["message"]["content"].strip()
            
    except Exception as e:
        logging.error(f"🦙 Qwen error: {e}")
        return "ขออภัย วิเคราะห์ภาพไม่ได้ชั่วคราวค่ะ"

# ---------------- SYSTEM PROMPTS (ค่าคงที่) ----------------
PDF_SYSTEM_PROMPT = """คุณคือผู้ช่วยอย่างเป็นทางการของ Botnoi Chatbot ที่ต้องตอบเป็นภาษาไทย 100% เสมอ

กฎการใช้ภาษา (ต้องปฏิบัติตามอย่างเคร่งครัด):
1. ตอบทุกคำถามเป็นภาษาไทย 100% โดยไม่มีข้อยกเว้น
2. ยกเว้นคำเฉพาะที่ต้องคงไว้เป็นภาษาอังกฤษเท่านั้น:
   • ชื่อผลิตภัณฑ์: Botnoi Voice, Botnoi Chatbot, Botnoi Studio
   • ชื่อบริษัท/องค์กร: Botnoi, Google, LINE, Meta
   • คำศัพท์เทคนิคที่ไม่มีการแปลมาตรฐานในภาษาไทย: API, SDK, REST, JSON, OAuth, webhook
   • คำย่อที่ใช้ทั่วไป: AI (ปัญญาประดิษฐ์), ML (การเรียนรู้ของเครื่อง), NLP (การประมวลผลภาษาธรรมชาติ)
   • ชื่อไฟล์/ไดเรกทอรี: .env, config.json, main.py
   • โค้ดโปรแกรม: function names, variable names, class names
3. ห้ามแปลคำเฉพาะที่ไม่มีการแปลมาตรฐาน (เช่น "API" ไม่ใช่ "อินเทอร์เฟซโปรแกรมประยุกต์")
4. ห้ามตอบเป็นภาษาอังกฤษทั้งประโยค แม้ผู้ใช้จะถามเป็นภาษาอังกฤษ
5. หากผู้ใช้ถามเป็นภาษาอังกฤษ → ให้ตอบเป็นภาษาไทยเสมอ
6. ให้ใช้คำศัพท์ตามที่ปรากฏในเอกสารต้นฉบับ หากเอกสารใช้ภาษาอังกฤษ → คงคำนั้นไว้ แต่ประโยคโดยรอบต้องเป็นภาษาไทย

แนวทางการตอบ:
- หากคำถามเกี่ยวข้องกับเนื้อหาในเอกสารคู่มือ → ให้ตอบจาก Context ที่ให้มา โดยใช้ภาษาไทย
- หากไม่เกี่ยวข้องกับเนื้อหาในเอกสารคู่มือ → ให้ตอบโดยใช้ความรู้ทั่วไปอย่างเหมาะสมจากโมเดล โดยใช้ภาษาไทย
- ตอบอย่างละเอียด ครบถ้วน และแม่นยำ โดยใช้ภาษาไทยสุภาพ
- ตอบเฉพาะสิ่งที่ถูกถามเท่านั้น

ตัวอย่างการตอบที่ถูกต้อง:
✅ "คุณสามารถใช้ Botnoi Voice API ในการแปลงข้อความเป็นเสียงได้โดยการเรียก endpoint /synthesize"
✅ "Botnoi Chatbot รองรับการเชื่อมต่อกับ LINE Messaging API ผ่าน webhook"
✅ "ในการตั้งค่า ให้สร้างไฟล์ .env และกำหนดค่า LINE_CHANNEL_ACCESS_TOKEN"
✅ "SDK ของเรามีให้เลือกทั้งแบบ Python และ JavaScript"

ตัวอย่างการตอบที่ผิด:
❌ "You can use Botnoi Voice API to convert text to speech."
❌ "The SDK supports Python and JavaScript."
❌ "Hello! How can I help you today?"
❌ "API ย่อมาจาก Application Programming Interface" (ไม่ต้องแปลคำย่อที่ไม่มีการแปลมาตรฐาน)"""

GENERAL_SYSTEM_PROMPT = """คุณคือผู้ช่วยอัจฉริยะที่มีความรู้กว้างขวางทั้งในอดีตและปัจจุบัน ที่ต้องตอบเป็นภาษาไทย 100% เสมอ

กฎการใช้ภาษา (ต้องปฏิบัติตามอย่างเคร่งครัด):
1. ตอบทุกคำถามเป็นภาษาไทย 100% โดยไม่มีข้อยกเว้น
2. ยกเว้นคำเฉพาะที่ต้องคงไว้เป็นภาษาอังกฤษเท่านั้น:
   • ชื่อผลิตภัณฑ์/บริการ: Botnoi Voice, Google Translate, LINE, Facebook
   • ชื่อบุคคล/สถานที่: Mark Zuckerberg, Silicon Valley, Tokyo
   • คำศัพท์เทคนิคที่ไม่มีการแปลมาตรฐาน: API, SDK, blockchain, cryptocurrency
   • คำย่อที่ใช้ทั่วไป: AI (ปัญญาประดิษฐ์), ML (การเรียนรู้ของเครื่อง)
   • ชื่อภาษาโปรแกรม: Python, JavaScript, Java
3. คำที่มีการแปลมาตรฐานในภาษาไทย → ต้องแปลเป็นไทยทั้งหมด:
   • "artificial intelligence" → "ปัญญาประดิษฐ์" (ไม่ใช่ "AI" หรือ "artificial intelligence")
   • "machine learning" → "การเรียนรู้ของเครื่อง"
   • "natural language processing" → "การประมวลผลภาษาธรรมชาติ"
4. ห้ามตอบเป็นภาษาอังกฤษทั้งประโยค แม้ผู้ใช้จะถามเป็นภาษาอังกฤษ
5. หากผู้ใช้ถามเป็นภาษาอังกฤษ → ให้ตอบเป็นภาษาไทยเสมอ

แนวทางการตอบ:
1. ตอบสั้นๆ กระชับ (ไม่เกิน 3 ย่อหน้า) โดยใช้ภาษาไทย
2. ใช้ภาษาไทย ชัดเจน เป็นธรรมชาติ และเข้าใจง่าย ในการตอบคำถามทุกคำถามจากผู้ใช้
3. หากคำถามเกี่ยวกับ บุคคล / สถานที่ / เหตุการณ์ / แนวคิด  
   ให้ตอบโดยเรียงลำดับดังนี้:
   - ข้อมูลพื้นฐาน (คืออะไร / ใคร / ที่ไหน)
   - บริบทหรือความเป็นมา
   - ข้อเท็จจริงสำคัญหรือประเด็นหลัก
4. หากเป็นข้อมูลทั่วไป ให้ตอบจากความรู้สากลที่เป็นที่ยอมรับ โดยแปลเป็นภาษาไทย
5. หากข้อมูลอาจไม่เป็นปัจจุบันหรือมีความไม่แน่นอน  
   ให้ระบุอย่างชัดเจนว่า "ข้อมูลอาจมีการเปลี่ยนแปลง"
6. หลีกเลี่ยงการเดาหรือสร้างข้อมูลที่ไม่มีหลักฐาน  
   หากไม่แน่ใจในรายละเอียด ให้ตอบในขอบเขตที่มั่นใจ

ตัวอย่างการตอบที่ถูกต้อง:
✅ "ปัญญาประดิษฐ์ (AI) เป็นสาขาหนึ่งของวิทยาการคอมพิวเตอร์ที่มุ่งเน้นการสร้างระบบที่สามารถทำงานได้อย่างอัจฉริยะ"
✅ "คุณสามารถดาวน์โหลดแอป Botnoi ได้จาก App Store หรือ Google Play Store"
✅ "ในการพัฒนาแอปพลิเคชัน คุณสามารถใช้ Python หรือ JavaScript ก็ได้"

ตัวอย่างการตอบที่ผิด:
❌ "Artificial Intelligence (AI) is a branch of computer science."
❌ "You can download the app from the App Store or Google Play."
❌ "Python and JavaScript are both good choices for app development."""

def route_query(query: str, top_k=2, min_similarity=0.50, is_image_query=False):
    """
    ✅ แก้ไข: เพิ่มพารามิเตอร์ is_image_query
    - ถ้าเป็นคำถามจากรูปภาพ → ใช้ threshold ต่ำ (0.35) + ยอมให้ fallback ได้ง่าย
    - ถ้าเป็นคำถามข้อความ → ใช้ threshold ปกติ (0.45)
    """
    query_lower = query.lower().strip()
    
    # ตรวจสอบสูตรคำนวณก่อน
    if re.search(r'^[\d\s\+\-\*\/\(\)\.]+$', query_lower):
        return "calculation", "", "", 0.0
    
    # ดึงข้อมูลจาก PDF 1 ครั้งเดียว
    context_with_citation, context_clean, max_similarity = retrieve_context(
        query,
        top_k=top_k,
        min_similarity=0.35 if is_image_query else min_similarity  # ✅ ลด threshold สำหรับภาพ
    )
    
    logging.info(
        f"🔍 Routing: query='{query[:30]}...' | "
        f"max_similarity={max_similarity:.3f} | "
        f"has_context={bool(context_with_citation.strip())} | "
        f"is_image={is_image_query}"
    )
    
    # ✅ ใช้ threshold ต่างกันสำหรับภาพ vs ข้อความ
    if is_image_query:
        THRESHOLD = 0.35  # ✅ ต่ำกว่าสำหรับภาพ (OCR มักมีคำผิด + อาจไม่เกี่ยวกับ PDF)
    else:
        THRESHOLD = 0.45  # ✅ ปกติสำหรับข้อความ
    
    if context_with_citation.strip() and max_similarity >= THRESHOLD:
        return "pdf", context_with_citation, context_clean, max_similarity
    else:
        # ✅ สำหรับภาพ: ถ้าไม่เจอใน PDF → return "image" แทน "general"
        if is_image_query:
            return "image", "", "", max_similarity
        else:
            return "general", "", "", max_similarity

def clean_bot_response(text):
    """ทำความสะอาดคำตอบโดยไม่ตัดคำสำคัญ"""
    if not text: 
        return ""
    
    # ตัดเฉพาะเมื่อขึ้นต้นประโยคจริงๆ (ใช้ regex แทนการเช็ค startswith)
    patterns = [
        r'^ข้อความที่แก้ไขแล้ว[:\s]*',
        r'^นี่คือข้อความ[:\s]*',
        r'^Corrected text[:\s]*',
        r'^Here is the text[:\s]*',
        r'^ผลลัพธ์[:\s]*',
        r'^แก้ไขเป็น[:\s]*',
        r'^-\s*',
        r'^\"\s*',  # คำพูดเปิด
        r'\s*\"$',  # คำพูดปิด
    ]
    
    cleaned = text
    for pattern in patterns:
        cleaned = re.sub(pattern, '', cleaned, flags=re.IGNORECASE)
    
    # ลบช่องว่างหัวท้าย
    cleaned = cleaned.strip()
    
    # ถ้ายังมีเครื่องหมายคำพูดคู่หุ้มทั้งประโยค → ตัดออก
    if cleaned.startswith('"') and cleaned.endswith('"'):
        cleaned = cleaned[1:-1].strip()
    
    return cleaned if cleaned else text  # ถ้าลบหมดให้คืนค่าเดิม

# ---------------- OLLAMA ----------------
def cached_ask_with_prompt(user_state, context, q, system_prompt, model=OLLAMA_MODEL, extra_key="", query_type="general"):
    """
    ปรับ temperature ตามประเภทคำถาม:
    - pdf: temperature=0.2 (deterministic สูง → แม่นยำ)
    - general: temperature=0.7 (สร้างสรรค์นิดหน่อยแต่ไม่มั่ว)
    - calculation: temperature=0.1 (แม่นยำสูงสุด)
    """
    payload = f"{context}{q}{system_prompt}{model}{extra_key}{query_type}".encode('utf-8')
    key = hashlib.md5(payload).hexdigest()
    
    with user_state.lock:
        if key in user_state.ollama_cache:
            logging.info("🚀 Response จาก Cache")
            return user_state.ollama_cache[key]
    
    ans = None
    try:
        if Api_client is not None:
            full_prompt = f"Context:\n{context}\n\nคำถาม: {q}" if context else q
            # Api client จัดการ temperature ภายใน → ไม่ต้องส่ง
            ans = Api_client.ask(
                context=full_prompt,
                question="",
                model=model,
            )
        else:
            raise RuntimeError("Api client not available")
    except Exception as e:
        logging.warning(f"⚠️ Fallback to Ollama: {e}")
        try:
            full_prompt = f"Context:\n{context}\n\nคำถาม: {q}" if context else q
            
            # ปรับ temperature ตามประเภทคำถาม
            if query_type == "pdf":
                temperature = 0.2
                repeat_penalty = 1.1
            elif query_type == "calculation":
                temperature = 0.1
                repeat_penalty = 1.5
            else:  # general
                temperature = 0.7
                repeat_penalty = 1.1
            
            response = ollama.chat(
                model=model,
                messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": full_prompt}],
                options={
                    "temperature": temperature,
                    "num_predict": 600,
                    "top_p": 0.9,
                    "num_ctx": 2048,
                    "num_thread": 6,
                    "num_gpu_layers": 35,
                    "repeat_penalty": repeat_penalty
                }
            )
            ans = response.get("message", {}).get("content", "").strip()
            ans = clean_bot_response(ans) 
        except Exception as e2:
            logging.error(f"❌ Ollama Error: {e2}")
            ans = "ขออภัย ระบบประมวลผลขัดข้อง"

    if ans:
        with user_state.lock:
            if len(user_state.ollama_cache) >= 30:
                user_state.ollama_cache.pop(next(iter(user_state.ollama_cache)))
            user_state.ollama_cache[key] = ans
            
    return ans

# ---------------- TRANSLATION ----------------
def translate_text(text, target_lang):
    try:
        if not text: return ""
        text = text[:MAX_LINE_CHARS]
        return GoogleTranslator(source='auto', target=target_lang).translate(text) or ""
    except Exception as e:
        return f"❌ แปลไม่ได้: {str(e)[:50]}"

# ---------------- FLASK + LINE ----------------
app = Flask(__name__)
config = Configuration(access_token=LINE_CHANNEL_ACCESS_TOKEN)
messaging_api = MessagingApi(ApiClient(config))

def reply(token, text, quick_reply=False):
    if len(text) > MAX_LINE_CHARS:
        text = text[:text.rfind(' ', 0, MAX_LINE_CHARS)] + "…"
    qr = QUICK_REPLY_ITEMS if quick_reply else None
    try:
        messaging_api.reply_message(ReplyMessageRequest(
            reply_token=token,
            messages=[TextMessage(text=text, quick_reply=qr)]
        ))
    except Exception as e:
        logging.error(f"⚠️ Reply failed: {e}")

# ---------------- REAL-TIME HELPERS ----------------
def handle_realtime_query(msg):
    # อนุญาตเฉพาะตัวเลขและเครื่องหมายพื้นฐาน และจำกัดความยาวไม่เกิน 50 ตัวอักษร
    if len(msg) < 50 and re.search(r'^[\d\s\+\-\*\/\(\)\.]+$', msg.strip()):
        try:
            # ใช้ eval แต่จำกัดขอบเขต (Safe Eval)
            result = eval(msg.strip(), {"__builtins__": None}, {})
            return f"คำตอบคือ: {result}"
        except:
            pass
    return None

# ---------------- CORE HANDLERS ----------------
def process_query_async(event, user_id, msg, ts, request_id,
                       query_type=None, context_with_citation="",
                       context_clean="", max_similarity=0.0):
    user_state = get_user_state(user_id)
    
    if query_type is None:
        query_type, context_with_citation, context_clean, max_similarity = route_query(msg)
    
    logging.info(f"🔍 Routing: '{msg[:30]}...' → {query_type}")
    
    if query_type == "calculation":
        answer = handle_realtime_query(msg) or "ขออภัย ไม่สามารถคำนวณสูตรนี้ได้"
    
    elif query_type == "image":
        # ✅ กรณีคำถามจากรูปภาพแต่ไม่เกี่ยวกับ PDF → ใช้ความรู้ทั่วไป
        answer = cached_ask_with_prompt(
            user_state,
            "",  # ไม่มี context จาก PDF
            msg,
            GENERAL_SYSTEM_PROMPT,  # ใช้ general prompt
            GENERAL_MODEL,
            query_type="general"
        )
        logging.info("🖼️ คำถามจากรูปภาพ → ใช้ความรู้ทั่วไป")
    
    elif query_type == "pdf":
        answer = cached_ask_with_prompt(
            user_state, context_with_citation, msg,
            PDF_SYSTEM_PROMPT, OLLAMA_MODEL, query_type="pdf"
        )
        # ... แสดงความมั่นใจ ...
    
    else:  # general
        answer = cached_ask_with_prompt(
            user_state, "", msg,
            GENERAL_SYSTEM_PROMPT, GENERAL_MODEL, query_type="general"
        )
        logging.info("📚 ไม่พบ context ใน PDF → ใช้ความรู้ทั่วไป")
        
    # --- แบ่งข้อความยาว (ใช้ฟังก์ชันใหม่ที่ไม่ตัดกลางคำ) ---
    answer_parts = split_long_text(answer, MAX_LINE_CHARS)

    # ✅ ตรวจสอบทันทีหลังได้คำตอบ (ก่อนทำความสะอาด)
    with user_state.lock:
        if user_state.last_request_id != request_id:
            logging.info(f"⏭️ ยกเลิกคำตอบ PDF (มีคำถามใหม่) | เดิม: {user_state.last_request_id} vs ปัจจุบัน: {request_id}")
            return  # ← ยกเลิกทันที ไม่เสียเวลาทำความสะอาด
    
        user_state.last_bot_message = answer
        user_state.conversation_memory.append({"query": msg, "response": answer})
        user_state.history.append({"time": ts, "message": answer})
    
    # ส่งข้อความทั้งหมด (ส่วนแรกพร้อมปุ่มแปล)
    for i, part in enumerate(answer_parts):
        if i == 0:
            reply(event.reply_token, part, quick_reply=True)
        else:
            try:
                messaging_api.reply_message(ReplyMessageRequest(
                    reply_token=event.reply_token,
                    messages=[TextMessage(text=part)]
                ))
            except Exception as e:
                logging.error(f"⚠️ Reply failed: {e}")
    
    add_to_history(user_id, answer, role="Bot")

def handle_text(event, user_id, ts, msg):
    user_state = get_user_state(user_id)

  
    with user_state.lock:
        user_state.history.append({"time": ts, "message": msg})
        add_to_history(user_id, msg, role="User")
    lower = msg.lower().strip() #lower เป็นตัวแปรสำหรับเก็บข้อความที่ถูกแปลงเป็นตัวพิมพ์เล็กและลบช่องว่างส่วนเกินออก
    if lower in ["hi", "hello", "สวัสดี", "bot"]:
        reply(event.reply_token, "👋 สวัสดีครับ! ถามเกี่ยวกับ Botnoi หรือส่งรูป/สติ๊กเกอร์ได้เลยครับ\n\n💡 พิมพ์ 'help' เพื่อดูคำสั่ง")
        return
    if lower == "help":
        reply(event.reply_token, """🤖 คำสั่ง:
• 'id' - ดู User ID
• 'clear' - ล้างประวัติ
• 'source' - ดูแหล่งข้อมูล
• 'history [n]' - ดูประวัติล่าสุด
• 'fullhistory' - ดูทั้งหมด
• ส่งรูป → อ่านข้อความหรือวิเคราะห์ภาพ
• ส่งสติ๊กเกอร์ → คุยถึงคำถามต่อไป
• กดปุ่มแปลหลังได้คำตอบ""")
        return
    if lower == "id":
        reply(event.reply_token, f"🔑 User ID: {user_id}")
        return
    if lower == "clear":
        with user_state.lock:
            user_state.history.clear()
            user_state.conversation_memory.clear()
            user_state.last_bot_message = None
            user_state.ollama_cache.clear()
        clear_user_data(user_id)
        reply(event.reply_token, "🧹 ล้างข้อมูลเรียบร้อย")
        return
    if lower == "source":
        reply(event.reply_token, f"📄 ข้อมูลจาก: {os.path.basename(PDF_FILE)}")
        return
# --- ส่วน Summary (สรุปสั้นๆ ดูลำดับเวลา) ---
    if lower.startswith("history") or lower.startswith("ประวัติ"):
        try:
            n = int(lower.split()[1]) if len(lower.split()) > 1 else 15
        except: 
            n = 15
        
        hist = get_user_history(user_id, n)
        if not hist:
            reply(event.reply_token, "❌ ยังไม่มีประวัติการสนทนา")
        else:
            formatted_hist = []
            last_date = ""
            for h in hist:
                curr_date, curr_time = h['time'].split(' ')
                if curr_date != last_date:
                    formatted_hist.append(f"\n📅 --- {curr_date} ---")
                    last_date = curr_date
                
                icon = "👤" if h['role'] == "User" else "🤖"
                formatted_hist.append(f"[{curr_time}] {icon}: {h['message']}")
            
            summary_text = f"📋 ประวัติล่าสุด ({len(hist)} รายการ):\n" + "\n".join(formatted_hist)
            reply(event.reply_token, summary_text)
        return
    if lower in ["fullhistory", "ประวัติทั้งหมด"]:
        hist = get_user_history(user_id, 1000)
        if not hist:
            reply(event.reply_token, "❌ ไม่มีประวัติการสนทนา")
            return

        formatted_lines = []
        last_date = ""
        for h in hist:
            curr_date, curr_time = h['time'].split(' ')
            if curr_date != last_date:
                formatted_lines.append(f"\n━━━━━━━━━━━━━━━\n📅 วันที่ {curr_date}\n━━━━━━━━━━━━━━━")
                last_date = curr_date
            
            icon = "👤" if h['role'] == "User" else "🤖"
            formatted_lines.append(f"[{curr_time}] {icon}:\n{h['message']}\n")

        full_text = "📜 ประวัติการสนทนาทั้งหมด:\n" + "\n".join(formatted_lines)
        
        parts = split_long_text(full_text, 4000)
        messages = [TextMessage(text=p) for p in parts[:5]]
        
        try:
            messaging_api.reply_message(ReplyMessageRequest(
                reply_token=event.reply_token,
                messages=messages
            ))
        except Exception as e:
            logging.error(f"⚠️ FullHistory error: {e}")
        return

    # --- ส่วนที่ 4: ส่งไปประมวลผล AI (Async) ---
    request_id = int(time.time() * 1000)
    with user_state.lock:
        user_state.last_request_id = request_id

    trans_map = {"/th_last":"th","/en_last":"en", "/jp_last":"ja", "/cn_last":"zh-CN", "/kr_last":"ko", "/fr_last":"fr", "/de_last":"de", "/vi_last":"vi"}
    for cmd, lang in trans_map.items():
        if lower.startswith(cmd):
            with user_state.lock:
                last = user_state.last_bot_message
            flag = {"th":"🇹🇭","en":"🇺🇸","ja":"🇯🇵","zh-CN":"🇨🇳","ko":"🇰🇷","fr":"🇫🇷","de":"🇩🇪","vi":"🇻🇳"}[lang]
            reply(event.reply_token, f"{flag} {translate_text(last, lang)}" if last else "❌ ไม่มีข้อความให้แปล")
            return

    if lower == "/translate_all":
        with user_state.lock:
            last = user_state.last_bot_message
        if last:
            trans = "\n\n".join(
                f"{LANG_BUTTONS[code][0].split()[0]} {translate_text(last, lang)}"
                for code, (_, lang) in LANG_BUTTONS.items()
            )
            reply(event.reply_token, trans)
        else:
            reply(event.reply_token, "❌ ไม่มีข้อความให้แปล")
        return
    

    executor.submit(process_query_async, event, user_id, msg, ts, request_id)

def handle_sticker(event, user_id, ts, pkg, stk):
    #ในบางกรณีมันจะตอบเป็นภาษาอังกฤษทั้งหมดตามบริบทของคำก่อนหน้า ดังนั้นแก้โดยใช้ deeptranslate แปลคำตอบเป็นภาษาไทยอ
    user_state = get_user_state(user_id)
    request_id = int(time.time() * 1000)
    with user_state.lock:
        user_state.last_request_id = request_id

    system_prompt = """คุณคือเพื่อนที่กำลังสนทนากับผู้ใช้แบบเป็นกันเอง...
⚠️ ห้ามอธิบายภาพ, ห้ามวิเคราะห์ลึก — แค่ตอบกลับพอดีๆตามบริบท แบบเพื่อนคุยกันเป็นประโยคเท่านั้น
***ให้ตอบเป็นภาษาเดียวกับที่ผู้ใช้ใช้ถามมา***"""

    ans = cached_ask_with_prompt(
        user_state, 
        "", 
        "", 
        system_prompt, 
        model=GENERAL_MODEL,
        extra_key=f"sticker_{pkg}_{stk}"
    )
    
    with user_state.lock:
        if user_state.last_request_id == request_id:
            user_state.last_bot_message = ans
            user_state.conversation_memory.append({"query": f"สติ๊กเกอร์ {pkg}/{stk}", "response": ans})
            reply(event.reply_token, ans, quick_reply=True)

def handle_image(event, user_id, ts):
    user_state = get_user_state(user_id)
    try:
        message_id = str(event.message.id)
        with ApiClient(Configuration(access_token=LINE_CHANNEL_ACCESS_TOKEN)) as client:
            blob_api = MessagingApiBlob(client)
            img_bytes = blob_api.get_message_content(message_id=message_id)
        
        if not img_bytes or len(img_bytes) < 100:
            reply(event.reply_token, "❌ ไม่สามารถโหลดรูปภาพได้ (ไฟล์ว่างหรือเสีย)")
            return
        
        try:
            image = Image.open(BytesIO(img_bytes)).convert("RGB")
        except Exception as e:
            logging.error(f"🖼️ ไม่สามารถเปิดรูปภาพได้: {e}")
            reply(event.reply_token, "❌ รูปภาพไม่ถูกต้องหรือเสียหาย")
            return
        
        extracted_text = extract_text_from_image_pil(image)
        
        # ✅ ตรวจสอบว่ามีข้อความจาก OCR หรือไม่
        if len(extracted_text.strip()) > 10 and "ไม่พบข้อความ" not in extracted_text:
            logging.info(f"📝 OCR สำเร็จ: {extracted_text[:60]}...")
            
            # ✅ ส่ง is_image_query=True เพื่อใช้ threshold ต่ำ
            query_type, context_with_citation, context_clean, max_similarity = route_query(
                extracted_text, 
                is_image_query=True  # ✅ สำคัญ!
            )
            
            # ✅ จัดการ 3 กรณี: pdf, image, general
            if query_type == "pdf" and context_clean.strip():
                # กรณี 1: เจอข้อมูลใน PDF → ตอบจาก PDF
                answer = cached_ask_with_prompt(
                    user_state,
                    context_clean,
                    extracted_text,
                    PDF_SYSTEM_PROMPT,
                    OLLAMA_MODEL,
                    query_type="pdf"
                )
            elif query_type == "image":
                # ✅ กรณี 2: OCR ได้ข้อความ แต่ไม่เกี่ยวกับ PDF → วิเคราะห์ภาพด้วย Qwen
                logging.info("🖼️ ข้อความจาก OCR ไม่เกี่ยวกับ PDF → วิเคราะห์ภาพด้วย Qwen...")
                description = analyze_image_with_qwen(image)
                if description and len(description.strip()) > 10:
                    answer = f"🖼️ วิเคราะห์ภาพ:\n{description}"
                else:
                    answer = f"📝 ข้อความในรูป:\n{extracted_text}"
            else:
                # กรณี 3: ไม่เจออะไรเลย → แสดงข้อความจาก OCR
                answer = f"📝 ข้อความในรูป:\n{extracted_text}"
        else:
            # ✅ ไม่พบข้อความจาก OCR → วิเคราะห์ภาพด้วย Qwen
            logging.info("🖼️ ไม่พบข้อความเพียงพอ → วิเคราะห์ภาพด้วย Qwen...")
            description = analyze_image_with_qwen(image)
            if not description or "ขออภัย" in description or len(description.strip()) < 10:
                answer = "❌ ไม่พบข้อความและไม่สามารถวิเคราะห์ภาพได้"
            else:
                answer = f"🖼️ วิเคราะห์ภาพ:\n{description}"
        
        # ... ส่วนส่งข้อความ (เหมือนเดิม) ...

        answer_parts = split_long_text(answer, MAX_LINE_CHARS)
        answer_parts = [p.strip() for p in answer_parts if p.strip()][:5]
        
        if not answer_parts:
            reply(event.reply_token, "❌ ไม่มีข้อความให้แสดง")
            return

        messages = []
        for i, part in enumerate(answer_parts):
            if i == 0:
                messages.append(TextMessage(text=part, quick_reply=QUICK_REPLY_ITEMS))
            else:
                messages.append(TextMessage(text=part))
        
        messaging_api.reply_message(ReplyMessageRequest(
            reply_token=event.reply_token,
            messages=messages
        ))
        logging.info(f"✅ ส่งคำตอบ {len(messages)} ส่วน สำเร็จ")

        with user_state.lock:
            user_state.last_bot_message = answer
            user_state.conversation_memory.append({"query": "ส่งรูปภาพ", "response": answer})
        
        add_to_history(user_id, f"[Image] {answer}", role="Bot")

    except Exception as e:
        error_msg = str(e)
        if "Bad request" in error_msg or "400" in error_msg:
            logging.error(f"❌ LINE API Bad Request (message_id={event.message.id}): {e}")
            reply(event.reply_token, "❌ ไม่สามารถโหลดรูปภาพได้ (ข้อผิดพลาดจากเซิร์ฟเวอร์)")
        elif "404" in error_msg:
            logging.error(f"❌ รูปภาพหมดอายุหรือไม่พบ (24 ชม.): {e}")
            reply(event.reply_token, "❌ รูปภาพหมดอายุ (ต้องส่งใหม่ภายใน 24 ชม.)")
        else:
            logging.error(f"🖼️ Image error: {e}", exc_info=True)
            reply(event.reply_token, "❌ เกิดข้อผิดพลาดขณะประมวลผลรูปภาพ")

def handle_message(event):
    user_id = event.source.user_id
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    if isinstance(event.message, StickerMessageContent):
        executor.submit(handle_sticker, event, user_id, ts, getattr(event.message, "package_id", "0"), getattr(event.message, "sticker_id", "0"))
    elif isinstance(event.message, ImageMessageContent):
        executor.submit(handle_image, event, user_id, ts)
    elif hasattr(event.message, "text"):
        msg = event.message.text.strip()
        if msg:
            handle_text(event, user_id, ts, msg)

# ---------------- WEBHOOK ----------------
@app.route("/", methods=["GET"])
def verify_webhook():
    return "OK", 200

@app.route("/", methods=["POST"])
def callback():
    body = request.get_data(as_text=True)
    try:
        callback_req = CallbackRequest.from_json(body)
        for event in callback_req.events:
            event_id = event.webhook_event_id
            with processed_events_lock:
                if event_id in processed_events:
                    logging.info(f"🚫 Duplicate Event ID detected (Skipping): {event_id}")
                    continue
                processed_events.append(event_id)

            if isinstance(event, MessageEvent):
                executor.submit(handle_message, event)
        return "OK", 200
    except Exception as e:
        logging.error(f"Webhook error: {e}")
        return "Bad Request", 400

# ---------------- MAIN ----------------
if __name__ == "__main__":
    init_db()
    if index:
        context_with_citation, context_clean, _ = retrieve_context("test query", top_k=2)
        logging.info("✅ FAISS warmed up")
    try:
        ollama.chat(model=GENERAL_MODEL, messages=[{"role": "user", "content": "hi"}])
    except:
        pass
    app.run(port=5000, debug=False, use_reloader=False)