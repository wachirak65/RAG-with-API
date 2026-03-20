# 🤖 Botnoi Assistant - คู่มือการติดตั้งและใช้งาน

ระบบแชทบอทอัจฉริยะที่ผสานข้อมูลจากเอกสาร PDF และความรู้ทั่วไป ให้บริการผ่าน LINE Messaging API

---

## 📊 ภาพรวมสถาปัตยกรรมระบบ (System Architecture)

```
┌─────────────────────────────────────────────────────────────────┐
│                    LINE Messaging API                            │
│                    (Webhook URL)                                 │
└────────────────────────┬────────────────────────────────────────┘
                         │ HTTPS
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Ngrok Tunnel                                   │
│              (Forward: https://xxx.ngrok.io → localhost:5000)   │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│              🎯 Main Application (app2.py)                        │
│              • Flask Webhook Server                              │
│              • Port: 5000                                        │
│              • รับ Webhook จาก LINE                              │
│              • จัดการ User State, Deduplication                  │
│              • Route คำถามไปยังโมเดลที่เหมาะสม                   │
└────────────────────────┬────────────────────────────────────────┘
                         │ Internal API Call
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│              🔧 API Service (Api_service.py)                      │
│              • FastAPI Backend                                   │
│              • Port: 8080                                        │
│              • /ask    : ถาม-ตอบด้วย LLM (Ollama)               │
│              • /ocr    : อ่านข้อความจากภาพ (EasyOCR)            │
│              • /qwen   : วิเคราะห์ภาพ (Qwen2.5-VL)              │
└────────────────────────┬────────────────────────────────────────┘
                         │
         ┌───────────────┼───────────────┐
         ▼               ▼               ▼
┌─────────────┐  ┌─────────────┐  ┌─────────────┐
│   Ollama    │  │  EasyOCR    │  │   FAISS     │
│  (LLM)      │  │  (OCR)      │  │  (Vector)   │
└─────────────┘  └─────────────┘  └─────────────┘
```

### 🔑 สรุปพอร์ตและการใช้งาน

| ไฟล์ | Framework | Port | หน้าที่ |
|------|-----------|------|---------|
| `app2.py` | Flask | **5000** | รับ Webhook จาก LINE, จัดการสถานะผู้ใช้, Route คำถาม |
| `Api_service.py` | FastAPI | **8080** | API Backend สำหรับ OCR, LLM, Image Analysis |
| `Api_client.py` | Python Class | - | Client สำหรับเรียก Api_service จาก app2.py |
| Ngrok | Tunnel | - | Forward `https://xxx.ngrok.io` → `localhost:5000` | ให้คัดลอก URL ของ ngrok ไปวางใน LINE Developer Console หรือ line Webhook URL|

---

## 🛠️ การติดตั้ง (Installation)

### ขั้นตอนที่ 1: ติดตั้ง Python และไลบรารี

```bash
# 1. สร้าง Virtual Environment (แนะนำ)
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# 2. ติดตั้งไลบรารีทั้งหมด
pip install -r requirements.txt
```

### ขั้นตอนที่ 2: ติดตั้งและตั้งค่า Ollama

```bash
# 1. ดาวน์โหลดและติดตั้ง Ollama จาก https://ollama.com/

# 2. โหลดโมเดลที่ระบบต้องใช้
ollama pull qwen2.5:7b      # สำหรับตอบคำถามทั่วไป
ollama pull qwen2.5vl:3b    # สำหรับวิเคราะห์ภาพ

# 3. ตรวจสอบว่าโมเดลโหลดสำเร็จ
ollama list
```

### ขั้นตอนที่ 3: ตั้งค่า Environment Variables

สร้างไฟล์ `.env` ในโฟลเดอร์โปรเจกต์:

```bash
# LINE Messaging API
LINE_CHANNEL_ACCESS_TOKEN=your_channel_access_token_here
LINE_CHANNEL_SECRET=your_channel_secret_here

# API Service Configuration (จะใส่ก็ได้ไม่ใส่ก็ได้)
Api_HOST=127.0.0.1
Api_PORT=8080

# Optional: Google Cloud Vision (ถ้าใช้)
GOOGLE_APPLICATION_CREDENTIALS=ocr-image8-9880c3a5ee5e.json
```

### ขั้นตอนที่ 4: ติดตั้ง Ngrok (สำหรับทดสอบ Webhook)

```bash
# 1. สมัครสมาชิกและดาวน์โหลดจาก https://ngrok.com/

# 2. แตกไฟล์และตั้งค่า Authtoken
ngrok config add-authtoken <your_authtoken_here>

# 3. (Optional) เพิ่มโฟลเดอร์ ngrok ลงใน System PATH
#    เพื่อให้เรียกใช้ `ngrok` ได้จากทุกที่
```

---

## 🚀 วิธีการรันระบบ (ตามลำดับ)

> ⚠️ **สำคัญ:** ต้องเปิด **3 Terminal พร้อมกัน** เพื่อให้ระบบทำงานครบทุกส่วน

### 🔹 Terminal ที่ 1: รัน Ollama Server

```bash
ollama serve
```
- รันค้างไว้เพื่อให้โมเดลพร้อมรับคำขอ
- ถ้าใช้ Ollama Desktop App ที่รันอยู่แล้วใน Background อาจข้ามขั้นตอนนี้ได้

### 🔹 Terminal ที่ 2: รัน API Service (FastAPI)

```bash
python -m mini.Api_service
```
- Server จะทำงานที่ `http://127.0.0.1:8080`
- ทดสอบ API ได้ที่: `http://127.0.0.1:8080/docs`

### 🔹 Terminal ที่ 3: รัน Main Application + Ngrok

```bash
# 1. รัน Flask App (Main Application)
python mini\app2.py #mini เป็นชื่อโฟลเดอร์สำหรับคนที่จะสร้างครอบคลุมอีกที

# 2. เปิด Terminal ใหม่ (หรือแท็บใหม่) รัน Ngrok
ngrok.exe http 5000
```

**ผลลัพธ์ที่ได้จาก Ngrok:**
```
Forwarding  https://a1b2c3d4.ngrok-free.app -> http://localhost:5000
```

👉 **นำ URL `https://a1b2c3d4.ngrok-free.app` ไปตั้งค่าเป็น Webhook URL ใน LINE Developers Console**

---

## � ลำดับการไหลของข้อมูล (Data Flow)

```
1. ผู้ใช้ส่งข้อความ/รูปภาพผ่าน LINE
         │
         ▼
2. LINE ส่ง Webhook → Ngrok → Flask (port 5000)
         │
         ▼
3. app2.py ตรวจสอบ Event Deduplication
         │
         ▼
4. Route คำถาม:
   ├── ถ้าเป็นคำถามทั่วไป → เรียก Ollama ผ่าน Api_client
   ├── ถ้าเป็นคำถามจากเอกสาร → ค้นหา FAISS + เรียก Ollama
   ├── ถ้าเป็นรูปภาพ → เรียก /ocr หรือ /qwen ที่ Api_service (port 8080)
   └── ถ้าเป็นคำสั่งพิเศษ → ประมวลผลใน app2.py โดยตรง
         │
         ▼
5. ส่งคำตอบกลับ → LINE → ผู้ใช้
```

---

## 💻 การทดสอบและการเรียกใช้ API

### ทดสอบผ่าน Browser (FastAPI Docs)

เปิดเบราว์เซอร์ไปที่: `http://127.0.0.1:8080/docs`

จะพบ Interactive API Documentation สำหรับทดสอบ:
- `POST /ask` - ถาม-ตอบข้อความ
- `POST /ocr` - อ่านข้อความจากภาพ
- `POST /qwen` - วิเคราะห์ภาพ
- `GET /health` - ตรวจสอบสถานะระบบ

### ทดสอบผ่าน Python Code (Api_client.py)

```python
from Api_client import ask, ocr_from_bytes, qwen_from_bytes

# 1. ทดสอบถาม-ตอบข้อความ
response = ask(
    context="Botnoi Voice API คือบริการแปลงข้อความเป็นเสียง",
    question="Botnoi Voice API คืออะไร?"
)
print(response)

# 2. ทดสอบ OCR จากภาพ
with open("test_image.png", "rb") as f:
    img_bytes = f.read()
ocr_text = ocr_from_bytes(img_bytes)
print(f"ข้อความที่อ่านได้: {ocr_text}")

# 3. ทดสอบวิเคราะห์ภาพ
vision_response = qwen_from_bytes(
    image_bytes=img_bytes,
    prompt="อธิบายสิ่งที่เห็นในภาพนี้เป็นภาษาไทย"
)
print(f"คำอธิบายภาพ: {vision_response}")
```

### ทดสอบผ่าน cURL

```bash
# ทดสอบ /ask
curl -X POST http://127.0.0.1:8080/ask \
  -H "Content-Type: application/json" \
  -d '{"context": "ทดสอบ", "question": "สวัสดี"}'

# ทดสอบ /health
curl http://127.0.0.1:8080/health
```

---

## ⚙️ การตั้งค่าเพิ่มเติม (Configuration)

### Environment Variables สำหรับ Api_service.py

| ตัวแปร | ค่าเริ่มต้น | คำอธิบาย |
|--------|------------|---------|
| `Api_HOST` | `127.0.0.1` | Host ที่ Api_service จะฟัง |
| `Api_PORT` | `8080` | Port ของ Api_service |
| `Api_OLLAMA_MODEL` | `qwen2.5:7b` | โมเดลสำหรับตอบข้อความ |
| `Api_QWEN_MODEL` | `qwen2.5vl:3b` | โมเดลสำหรับวิเคราะห์ภาพ |
| `Api_NUM_PREDICT` | `600` | ความยาวคำตอบสูงสุดของ LLM |

### การเปลี่ยน Port (ถ้าจำเป็น)

หากพอร์ต 5000 หรือ 8080 ถูกใช้งานอยู่:

```bash
# 1. แก้ไขใน .env
Api_PORT=8081

# 2. แก้ไขใน app2.py (ถ้าใช้ Flask)
app.run(port=5001)

# 3. รัน Ngrok ตามพอร์ตใหม่
ngrok.exe http 5001
```

---

## 🔍 Ngrok: ทำไมต้องใช้? และข้อควรรู้

### ✅ เมื่อไหร่ควรใช้ Ngrok
- พัฒนาบนเครื่องส่วนตัว (Localhost)
- ทดสอบ Webhook จาก LINE โดยไม่ต้องเช่า Server
- ต้องการให้ระบบรับคำขอจากอินเทอร์เน็ตชั่วคราว

### ❌ เมื่อไหร่ไม่ควรใช้ Ngrok
- ใช้งานจริงใน Production
- มีผู้ใช้จำนวนมาก (>40 request/นาที สำหรับ Free Plan)
- ต้องการ URL คงที่ (Free Plan เปลี่ยนทุกครั้งที่รีสตาร์ท)

### ⚠️ ข้อจำกัดของ Ngrok Free Plan
| ข้อจำกัด | รายละเอียด |
|---------|-----------|
| URL เปลี่ยนทุกครั้ง | ต้องอัปเดต Webhook URL ใหม่ทุกครั้งที่รีสตาร์ท |
| Rate Limit | ~40 connections/minute |
| ไม่เหมาะสำหรับ Production | อาจมีการดีเลย์หรือตัดการเชื่อมต่อ |
| ต้องรันคู่กับ App | ถ้าปิด Ngrok หรือ App อย่างใดอย่างหนึ่ง → ระบบขาด |

### 🎯 คำแนะนำสำหรับนักศึกษา/โปรเจกต์
```
✅ ใช้ Ngrok สำหรับ:
- ทดสอบพัฒนาบนเครื่องส่วนตัว
- สาธิตโปรเจกต์ให้อาจารย์ดู
- ทดสอบ Webhook ก่อนขึ้นจริง

❌ ไม่ควรใช้ Ngrok สำหรับ:
- ระบบที่ใช้งานจริงกับผู้ใช้จำนวนมาก
- ระบบที่ต้องการความเสถียรสูง

💡 ทางเลือกอื่นสำหรับ Production:
- เช่า VPS (DigitalOcean, AWS, Google Cloud)
- ใช้ PaaS ฟรี (Render, Railway, Fly.io)
- ใช้ Cloudflare Tunnel (ฟรี + URL คงที่)
```

---

## 🐛 การแก้ไขปัญหาที่พบบ่อย (Troubleshooting)

| ปัญหา | สาเหตุที่เป็นไปได้ | วิธีแก้ไข |
|-------|------------------|---------|
| **Webhook ไม่ทำงาน** | URL ผิด / Token หมดอายุ / Ngrok ไม่รัน | ตรวจสอบ LINE Console, รัน `ngrok http 5000` ใหม่ |
| **Api_service ไม่เชื่อมต่อ** | Port 8080 ถูกใช้ / Ollama ไม่รัน | ตรวจสอบ `netstat -ano \| findstr 8080`, รัน `ollama serve` |
| **Ollama ไม่พบโมเดล** | โมเดลยังไม่ได้ดึง / ชื่อโมเดลผิด | รัน `ollama pull qwen2.5:7b`, ตรวจสอบชื่อใน .env |
| **OCR อ่านภาษาไทยผิด** | ภาพคุณภาพต่ำ / ฟอนต์พิเศษ | ใช้ Image Enhancement, ลด text_threshold ใน EasyOCR |
| **คำตอบช้า (>10 วินาที)** | โหลดโมเดลครั้งแรก / CPU ไม่พอ | ใช้ Lazy Loading, ลด `num_predict`, เพิ่ม RAM |
| **Reply Token หมดอายุ** | ประมวลผลนาน >1 นาที | ส่งทุกข้อความใน `reply()` ครั้งเดียว (สูงสุด 5 ข้อความ) |
| **Memory เต็ม** | โหลดหลายโมเดลพร้อมกัน | ใช้ `device='cpu'`, ลด `num_gpu_layers`, ปิดโมเดลที่ไม่ใช้ |

### ตรวจสอบ Log

```bash
# ดู Log แบบ Real-time
tail -f logs/app.log  # Linux/Mac
type logs\app.log     # Windows

# ค้นหาเฉพาะ Error
grep "ERROR" logs/app.log
```

### ทดสอบ Health Check

```bash
# ทดสอบ Api_service
curl http://127.0.0.1:8080/health

# ทดสอบ Flask App
curl http://127.0.0.1:5000/
```

---

## 📁 โครงสร้างไฟล์โปรเจกต์

```
project/
├── app2.py                 # Flask Webhook (Main App, Port 5000)
├── mini/
│   ├── Api_service.py      # FastAPI Backend (Port 8080)
│   ├── Api_client.py       # Client สำหรับเรียก Api_service
│   └── __init__.py
├── requirements.txt        # Dependencies
├── .env                    # Environment Variables
├── .env.example            # Template สำหรับ .env
├── Using_Platform_Botnoi.pdf  # เอกสารความรู้ (RAG)
├── Using_Platform_Botnoi.index # FAISS Index
├── Using_Platform_Botnoi.pkl   # FAISS Data
├── botnoi_data2.db         # SQLite Database (ประวัติการสนทนา)
├── logs/
│   └── app.log             # Log File
└── README.md               # คู่มือนี้
```

---

> **🎓 หมายเหตุสำหรับนักศึกษาสหกิจศึกษา:**  
> คู่มือนี้ออกแบบมาสำหรับการพัฒนาและทดสอบบนเครื่องส่วนตัว (Local Development)  
> สำหรับการนำไปใช้งานจริง ควรปรึกษาอาจารย์ที่ปรึกษาหรือทีมงานบริษัทเพื่อวางแผนการ Deploy บน Production Environment ที่เหมาะสม

---
นอกจากนี้ถ้าอยากสร้างบอทใน line เอง
### 1. การตั้งค่า LINE Messaging API

#### 1.1 สร้าง Provider
1. เข้า LINE Developers Console: https://developers.line.biz/console/
2. กด "Create" ที่ส่วน Provider
3. กรอกข้อมูล Provider (ชื่อ, อีเมล, โลโก้)
4. กด "Create"

#### 1.2 สร้าง Channel
1. เลือก Provider ที่สร้าง
2. กด "Create" ที่ส่วน LINE Login
3. เลือก "Bot" เป็นประเภท Channel
4. กรอกข้อมูล Channel (ชื่อ, คำอธิบาย, ไอคอน)
5. กด "Create"

#### 1.3 ตั้งค่า Channel Secret และ Access Token
1. เข้า Channel Settings
2. คัดลอก **Channel Secret**
3. กด "Issue" ที่ **Channel Access Token**
4. คัดลอก Token (เก็บไว้เป็นความลับ!)

---

## 💬 ตัวอย่างคำถามที่บอทตอบได้ (Example Prompts)

เนื่องจากระบบเชื่อมต่อกับ LLM (Qwen2.5) คู่กับเอกสาร RAG (คู่มือ Botnoi) และรองรับรูปภาพ คุณสามารถทดสอบพิมพ์คำถามเหล่านี้ใน LINE ได้:

### 📖 คำถามเกี่ยวกับคู่มือ Botnoi (RAG)
- "Flex Message คืออะไร ประกอบด้วยอะไรบ้าง?"
- "Botnoi Voice API คือบริการแปลงข้อความเป็นเสียงใช่ไหม?"
- "วิธีเชื่อมต่อ Dialogflow กับ Botnoi ทำยังไง?"
- "ถ้าอยากทำ Rich Menu ต้องตั้งค่าตรงไหน?"

### 🧠 คำถามความรู้ทั่วไป (General LLM)
- "ช่วยเขียนโค้ด Python สำหรับคำนวณหาค่าเฉลี่ยหน่อย"
- "อธิบายความแตกต่างระหว่าง AI กับ Machine Learning ให้เข้าใจง่ายๆ ภายใน 3 บรรทัด"
- "พรุ่งนี้จะไปเที่ยวทะเล ช่วยแนะนำของที่ต้องเตรียมหน่อย"

### 🖼️ คำถามเกี่ยวกับการวิเคราะห์ภาพ (OCR / Vision)
*(ส่งรูปภาพเข้าไปในแชท LINE ก่อน หรือส่งพร้อมคำบรรยาย)*
- **(ส่งรูปถ่ายเอกสาร/สลิปโอนเงิน)** "ช่วยพิมพ์ข้อความในรูปนี้ออกมาให้หน่อย"
- **(ส่งรูปวิว/สินค้า)** "ในภาพนี้มีอะไรบ้าง อธิบายให้ฟังหน่อย"
- **(ส่งรูปกราฟิก)** "ภาพนี้ใช้โทนสีอะไร และมีข้อความว่าอะไรบ้าง"
