import os
import csv

for d in ['DATASET', '../DATASET', 'splits', 'backend', 'audit_reports']:
    print(f"Exists '{d}': {os.path.exists(d)}")

if os.path.exists('DATASET'):
    print("DATASET contents:", os.listdir('DATASET'))
    if os.path.exists('DATASET/splits'):
        print("DATASET/splits contents:", os.listdir('DATASET/splits'))
