import pandas as pd
import numpy as np
import os

TOTAL_DATA = 1000
OUTPUT_FILE = '../data/processed/training_data_dummy.csv'

# Mapping Grade ke Angka
# Kita gunakan batas bawah standar untuk menentukan Grade
def convert_score_to_grade_value(score):
    if score >= 85: return 5  # A
    elif score >= 75: return 4  # B
    elif score >= 60: return 3  # C
    elif score >= 50: return 2  # D
    else: return 1            # E

# Profil distribusi tetap sama (Mean/Std), tapi outputnya nanti didiskretkan
profiles = {
    'AI':   {'mean': [85, 80, 75, 95], 'std': 5},
    'DATA': {'mean': [85, 85, 90, 85], 'std': 5},
    'NLP':  {'mean': [80, 85, 75, 92], 'std': 5},
    'RPL':  {'mean': [80, 95, 85, 70], 'std': 6},
    'PENG': {'mean': [75, 90, 80, 65], 'std': 6},
    'GRAF': {'mean': [90, 75, 60, 70], 'std': 7},
    'HCI':  {'mean': [70, 85, 70, 60], 'std': 7},
    'JAR':  {'mean': [75, 75, 70, 60], 'std': 8},
    'IOT':  {'mean': [75, 85, 70, 65], 'std': 6},
}

def generate_data():
    data = []
    samples_per_category = TOTAL_DATA // len(profiles)
    
    print(f"🔄 Generating {TOTAL_DATA} data dummy (Skala 1-5)...")
    
    for category, dist in profiles.items():
        # Generate raw score dulu
        algoritma = np.random.normal(dist['mean'][0], dist['std'], samples_per_category)
        pemrograman = np.random.normal(dist['mean'][1], dist['std'], samples_per_category)
        basis_data = np.random.normal(dist['mean'][2], dist['std'], samples_per_category)
        ai_score = np.random.normal(dist['mean'][3], dist['std'], samples_per_category)
        
        for i in range(samples_per_category):
            # Konversi Score -> Grade Value (1-5)
            row = {
                'nilai_algoritma_struktur_data': convert_score_to_grade_value(algoritma[i]),
                'nilai_pemrograman': convert_score_to_grade_value(pemrograman[i]),
                'nilai_basis_data': convert_score_to_grade_value(basis_data[i]),
                'nilai_kecerdasan_buatan': convert_score_to_grade_value(ai_score[i]),
                'kode_area_riset': category
            }
            data.append(row)
    
    df = pd.DataFrame(data)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"✅ Dataset tersimpan! Contoh data:")
    print(df.head())

if __name__ == '__main__':
    generate_data()