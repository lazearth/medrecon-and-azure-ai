from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import os
import hashlib
import json
import base64
import qrcode
from io import BytesIO
from dotenv import load_dotenv
from openai import AzureOpenAI, api_key
from azure.core.credentials import AzureKeyCredential
from azure.ai.formrecognizer import DocumentAnalysisClient

load_dotenv()

# สร้างแอป FastAPI
app = FastAPI(title="Thai MedRecon AI API", version="1.0")

# --- CORS SETUP ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- MOCK DATA ---
MOCK_INVENTORY = [
    {"tmt_id": "101", "name": "Amlodipine 5mg", "class": "Antihypertensive", "stock": 500},
    {"tmt_id": "102", "name": "Enalapril 5mg", "class": "ACE Inhibitor", "stock": 200},
    {"tmt_id": "103", "name": "Simvastatin 20mg", "class": "Statin", "stock": 150},
    {"tmt_id": "104", "name": "Azithromycin 250mg", "class": "Antibiotic", "stock": 100},
]

# --- PYDANTIC MODELS ---
class CopilotRequest(BaseModel):
    scanned_text: str
    new_med: str
    is_ocr: bool = False

class PatientWalletRequest(BaseModel):
    pid: str
    meds: str

# --- API ENDPOINTS ---

@app.post("/api/patient/qr", summary="สร้าง QR Code จากประวัติยาผู้ป่วย")
async def generate_qr_image(request: PatientWalletRequest):
    """สร้างข้อมูลที่ผ่านการ Hash Identity และแปลงเป็นภาพ QR Code[cite: 1, 3]"""
    try:
        salt = "TH-MED-RECON-2026"
        # Hash เลขบัตร ป้องกันการระบุตัวตน (PDPA)[cite: 3]
        h_id = hashlib.sha256((request.pid + salt).encode()).hexdigest()
        
        payload = {
            "h_id": h_id,
            "meds": [m.strip() for m in request.meds.split(",")],
            "ts": "2026-05-02"
        }
        
        # วาด QR Code ด้วย Python
        qr = qrcode.make(json.dumps(payload))
        buf = BytesIO()
        qr.save(buf, format="PNG")
        
        # แปลงภาพเป็น Base64
        qr_base64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        
        return {
            "status": "success", 
            "qr_image": f"data:image/png;base64,{qr_base64}"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/ocr", summary="อัปโหลดรูปซองยาเพื่อสกัดข้อความ (OCR)")
async def extract_text_from_image(file: UploadFile = File(...)):
    """รับไฟล์รูปภาพจาก Frontend แล้วส่งไปให้ Azure Document Intelligence สกัดข้อความ"""
    try:
        image_bytes = await file.read()
        client = DocumentAnalysisClient(
            endpoint=os.getenv("AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT"), 
            credential=AzureKeyCredential(os.getenv("AZURE_DOCUMENT_INTELLIGENCE_KEY"))
        )
        poller = client.begin_analyze_document("prebuilt-read", image_bytes)
        result = poller.result()

        detected_text = []
        for page in result.pages:
            for line in page.lines:
                detected_text.append(line.content)
                
        return {"status": "success", "extracted_text": " ".join(detected_text)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/copilot", summary="รัน AI Copilot เพื่อตรวจสอบ DDI")
async def run_ai_copilot(request: CopilotRequest):
    """รับข้อมูลประวัติยาและยาใหม่จาก Frontend เพื่อให้ AI วิเคราะห์ DDI[cite: 1]"""
    try:
        client = AzureOpenAI(
            azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"), 
            api_key=os.getenv("AZURE_OPENAI_KEY"),  
            api_version=os.getenv("AZURE_OPENAI_VERSION", "2024-02-15-preview")
        )
        
        context_type = "ข้อความดิบจาก OCR" if request.is_ocr else "Verified List"
        
        prompt = f"""
        คุณเป็นเภสัชกร AI (Thai Clinical Pharmacist)
        ประวัติยาเดิมของผู้ป่วย ({context_type}): "{request.scanned_text}"
        ยาใหม่ที่แพทย์ต้องการสั่ง: "{request.new_med}"
        ยาที่มีในคลังโรงพยาบาล (JSON): {json.dumps(MOCK_INVENTORY)}
        
        ให้ทำงานตามขั้นตอนต่อไปนี้อย่างเคร่งครัด:
        1. Extract: สกัดเฉพาะ "ชื่อยาและขนาด" ที่ซ่อนอยู่ในประวัติยาเดิมของผู้ป่วย
        2. Check DDI: ตรวจสอบปฏิกิริยาระหว่างยา (Drug-Drug Interaction) ระหว่าง "ยาที่สกัดได้จากข้อ 1" กับ "ยาใหม่ที่แพทย์ต้องการสั่ง"[cite: 1]
        3. Evaluate & Suggest:
           - หากพบความเสี่ยงสูง ให้เตือนด้วย [🚨 อันตราย] พร้อมอธิบายเหตุผลทางการแพทย์สั้นๆ[cite: 1]
           - แนะนำยาในคลังโรงพยาบาล (จาก JSON ที่ให้ไปเท่านั้น) ที่ปลอดภัยกว่าและสามารถใช้แทนยาใหม่ได้[cite: 1]
           - หากไม่พบอันตราย ให้ตอบ [✅ ปลอดภัย]
           
        ตอบผลลัพธ์สุดท้ายเป็นภาษาไทย สั้น กระชับ เป็น Bullet Point สำหรับให้แพทย์อ่านในห้องตรวจ
        """
        
        response = client.chat.completions.create(
            model=os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o"),
            messages=[{"role": "system", "content": prompt}],
            temperature=0.2 
        )
        return {"status": "success", "advice": response.choices[0].message.content}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))