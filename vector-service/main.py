from fastapi import FastAPI, HTTPException, requests
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModel
import torch
import torch.nn.functional as F
import faiss
import mysql.connector
import numpy as np
import os

app = FastAPI()

# --- KONFIGURASI MODEL INDOJAVE ---
MODEL_NAME = "fathan/indojave-codemixed-bert-base"

print(f"Loading tokenizer & model: {MODEL_NAME}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME)
print("Model loaded successfully.")

DB_HOST=os.getenv("DB_HOST")
DB_NAME=os.getenv("DB_NAME")
DB_USER=os.getenv("DB_USER")
DB_PASSWORD=os.getenv("DB_PASSWORD")
DB_PORT=os.getenv("DB_PORT")

# --- KONFIGURASI DATABASE ---
db_config = {
    "host": DB_HOST,
    "user": DB_USER,
    "password": DB_PASSWORD,
    "database": DB_NAME,
    "port": DB_PORT
}

# Variable Global
index = None
stored_texts = [] # Menyimpan teks asli (Pertanyaan + Jawaban)

# --- FUNGSI UTAMA EMBEDDING (Mean Pooling) ---
def generate_embeddings(texts):
    """
    Mengubah list teks menjadi vector menggunakan metode Mean Pooling.
    Diperlukan karena kita pakai raw transformers, bukan sentence-transformers.
    """
    # 1. Tokenisasi
    encoded_input = tokenizer(texts, padding=True, truncation=True, return_tensors='pt')
    
    # 2. Forward pass ke Model
    with torch.no_grad():
        model_output = model(**encoded_input)

    # 3. Mean Pooling (Merata-rata semua token)
    # Token embeddings ada di model_output.last_hidden_state
    token_embeddings = model_output.last_hidden_state 
    attention_mask = encoded_input['attention_mask']

    # Perluas mask agar dimensinya sama dengan embeddings
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    
    # Hitung rata-rata, abaikan padding tokens
    sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
    sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
    
    embeddings = sum_embeddings / sum_mask
    
    # (Opsional) Normalisasi agar bisa dipakai untuk Cosine Similarity via L2 Distance
    embeddings = F.normalize(embeddings, p=2, dim=1)
    
    return embeddings.numpy()

# --- FUNGSI BUILD INDEX FAISS ---
def build_index():
    global index, stored_texts
    print("Fetching data from MySQL...")
    
    try:
        conn = mysql.connector.connect(**db_config)
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT pertanyaan, jawaban FROM pertanyaan")
        rows = cursor.fetchall()
        conn.close()
    except Exception as e:
        print(f"Error connecting to DB: {e}")
        return

    if not rows:
        print("Data kosong! Index tidak dibangun.")
        return

    # Format data yang disimpan: "Tanya: ... Jawab: ..."
    # Ini yang akan dikirim ke n8n/Groq nanti
    stored_texts = [f"Pertanyaan: {row['pertanyaan']}\nJawaban: {row['jawaban']}" for row in rows]
    
    # Ambil pertanyaan saja untuk di-embed (agar pencarian fokus ke pertanyaan user)
    questions = [row['pertanyaan'] for row in rows]
    
    print(f"Generating embeddings for {len(questions)} items...")
    embeddings = generate_embeddings(questions)
    
    # Setup FAISS
    dimension = embeddings.shape[1] # Biasanya 768 untuk BERT base
    index = faiss.IndexFlatL2(dimension)
    
    # Masukkan vector ke FAISS
    index.add(embeddings.astype('float32'))
    print(f"Index built successfully with {len(rows)} vectors.")

# Build index saat aplikasi start
build_index()

# --- API ENDPOINTS ---

class SearchQuery(BaseModel):
    query: str

@app.post("/search")
def search_faq(item: SearchQuery):
    if index is None or index.ntotal == 0:
        return {"result": "TIDAK_ADA", "score": 0, "debug": "Index kosong"}

    # 1. Embed query user
    query_vector = generate_embeddings([item.query]).astype('float32')
    
    # 2. Cari di FAISS (Top 1)
    D, I = index.search(query_vector, 1) 
    
    distance = float(D[0][0])
    idx = int(I[0][0])
    
    # Threshold Logic
    # Jarak L2 (Euclidean): Semakin KECIL semakin MIRIP.
    # Karena sudah dinormalisasi, range biasanya 0.0 - 1.4
    # Angka 0.8 - 1.0 biasanya batas aman kemiripan.
    # Silakan eksperimen dengan angka 0.8 ini.
    THRESHOLD = 0.8
    
    if idx == -1 or distance > THRESHOLD: 
        return {
            "result": "TIDAK_ADA", 
            "score": distance,
            "match_found": False
        }

    return {
        "result": stored_texts[idx], 
        "score": distance,
        "match_found": True
    }

@app.post("/refresh")
def refresh_index():
    build_index()
    return {"status": "Index rebuilt"}