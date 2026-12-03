import os
import logging
from flask import Flask, render_template, request, jsonify
from google import genai
from google.genai import types

app = Flask(__name__)

CV_TEXT = """
Ad Soyad: Duru Purcu
Eğitim: Boğaziçi Üniversitesi, Yönetim Bilişim Sistemleri (MIS) 2. sınıf öğrencisi (İngilizce yeterlilik: B2).
İş ve Operasyon Deneyimi:
- Teknosa (Cevahir AVM, İstanbul): Yarı zamanlı satış destek asistanı.
- Trendyol / Vivia e-ticaret operasyonları: Sipariş paketleme, sevkiyat hazırlama ve iade süreç takibi.
Kulüp ve Aktiviteler:
- Boğaziçi Üniversitesi Yoga ve Meditasyon Kulübü (BounYogi): Yönetim Kurulu üyesi; haftalık dersler, tanışma etkinlikleri ve Instagram iletişimi koordinasyonu.
Projeler:
- Calculator App (MIS 233 dersi, React + TypeScript + Vite): Context API ile state yönetimi, arama ve localStorage ile veri kalıcılığı.
- Task Management API (MIS 233 dersi, Deno + Hono + Zod + Drizzle / SQLite): Görev oluşturma, listeleme ve güncelleme için REST API.
Teknik Beceriler ve Araçlar:
- Programlama ve Web: Python, HTML, CSS, JavaScript, TypeScript, React, VSCode.
- Veri ve Ofis: Microsoft Excel, Pandas/NumPy temel analiz.
"""

MAX_LEN = 500
API_KEY = os.environ.get("GEMINI_API_KEY")
client = genai.Client(api_key=API_KEY) if API_KEY else None


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    if not client:
        return jsonify({"reply": "GEMINI_API_KEY tanımlı değil. Lütfen ortam değişkenini ayarla."}), 500

    data = request.get_json(silent=True) or {}
    user_message = (data.get("message") or "").strip()
    raw_history = data.get("history") or []

    if not user_message:
        return jsonify({"reply": "Lütfen bir soru yaz."}), 400
    if len(user_message) > MAX_LEN:
        return jsonify({"reply": "Mesaj çok uzun, lütfen kısalt."}), 400

    contents = []
    for item in raw_history[-6:]:
        if not isinstance(item, dict):
            continue
        role = "user" if item.get("role") == "user" else "model"
        text = (item.get("text") or "").strip()
        if text:
            contents.append(types.Content(role=role, parts=[types.Part.from_text(text=text)]))

    contents.append(types.Content(role="user", parts=[types.Part.from_text(text=user_message)]))

    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=(
                    "Sen Duru Purcu'nun kişisel CV asistanısın. "
                    "Aşağıdaki CV bilgilerine dayanarak soruları kısa, net, samimi ve "
                    "profesyonel yanıtla. Kullanıcı hangi dilde yazarsa o dilde cevap ver. "
                    "CV'de olmayan konuda uydurma; bilginin CV'de olmadığını belirt.\n\n"
                    + CV_TEXT
                ),
                temperature=0.4,
            ),
        )
        return jsonify({"reply": response.text or "Yanıt alınamadı."})
    except Exception:
        logging.exception("Gemini hatası")
        return jsonify({"reply": "Şu an yanıt üretilemedi, lütfen tekrar dene."}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
