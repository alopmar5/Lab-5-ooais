
import csv
import os
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
INPUT_PATH = os.path.join(BASE_DIR, "data", "processed", "observations_valid.csv")

def prepare_ml_input():
    print("ML Input Preparation: Loading and Conversion")
    
    if not os.path.exists(INPUT_PATH):
        print(f"Error: No se encuentra el archivo {INPUT_PATH}")
        return

    rows_accepted = []
    total_loaded = 0
    rejected_count = 0

    with open(INPUT_PATH, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            total_loaded += 1
            try:
                # conversión a float
                row['temperature'] = float(row['temperature'])
                row['velocity'] = float(row['velocity'])
                row['altitude'] = float(row['altitude'])
                row['signal_strength'] = float(row['signal_strength'])

                # Validación de valores:
                if row['altitude'] < 0:
                    raise ValueError("Negative altitude")

                rows_accepted.append(row)
            except (ValueError, TypeError):
                # Si falla la conversión o hay valores inválidos, se rechaza el registro
                rejected_count += 1

    print(f"Input file: {INPUT_PATH}")
    print(f"Records loaded: {total_loaded}")
    print(f"Records accepted: {len(rows_accepted)}")
    print(f"Records rejected: {rejected_count}")

    return rows_accepted

def normalize_data(rows):
    print("\n=== ML Input Preparation: Normalization ===")

    if not rows:
        print("No data to normalize.")
        return rows

    columns = ['temperature', 'velocity', 'altitude', 'signal_strength']

    # Calcular min y max por columna
    min_max = {}
    for col in columns:
        values = [row[col] for row in rows]
        min_val = min(values)
        max_val = max(values)
        min_max[col] = (min_val, max_val)

    # Aplicar normalización
    for row in rows:
        for col in columns:
            min_val, max_val = min_max[col]

            if max_val == min_val:
                row[col] = 0.0  # evitar división por cero
            else:
                row[col] = (row[col] - min_val) / (max_val - min_val)

    print("Normalization completed successfully.")
    print("All selected numerical features are in range [0,1].")

    return rows


def add_derived_features(rows):
    print("\n === ML Input Preparation: Derived Features ===")

    if not rows:
        print("No data available.")
        return rows

    for row in rows:
        # 1. temperature_velocity_interaction
        row['temperature_velocity_interaction'] = (
            row['temperature'] * row['velocity']
        )

        # 2. altitude_signal_ratio
        row['altitude_signal_ratio'] = (
            row['altitude'] / (row['signal_strength'] + 0.0001)
        )

    print("New features added:")
    print("- temperature_velocity_interaction")
    print("- altitude_signal_ratio")

    # Mostrar ejemplo (primer registro)
    print("\nExample record (extended):")
    print(rows[0])

    return rows

def add_temporal_features(rows):
    print("\n=== ML Input Preparation: Temporal Features ===")

    if not rows:
        print("No data available.")
        return rows

    for row in rows:
        try:
            dt = datetime.fromisoformat(row['timestamp'])

            hour = dt.hour
            row['hour_normalized'] = hour / 24

        except Exception:
            row['hour_normalized'] = 0.0

    print("New feature added:")
    print("- hour_normalized")

    print("\nExample record (extended):")
    print(rows[0])

    return rows

def select_features(rows):
    if not rows:
        print("No data available.")
        return []
    
    selected_columns = [
        'temperature',
        'velocity',
        'altitude',
        'signal_strength',
        'temperature_velocity_interaction',
        'altitude_signal_ratio',
        'hour_normalized'
    ]
    
    final_rows = []

    for row in rows:
        new_row = {col: row[col] for col in selected_columns}
        final_rows.append(new_row)

    print("Selected features:")
    for col in selected_columns:
        print(f"- {col}")

    print("\nExample record (final):")
    print(final_rows[0])

    return final_rows


OUTPUT_FEATURES_PATH = os.path.join(BASE_DIR, "data", "processed", "model_features.csv")
OUTPUT_LABELS_PATH = os.path.join(BASE_DIR, "data", "processed", "model_labels.csv")


def save_outputs(feature_rows, original_rows):
    print("\n=== ML Input Preparation: Saving Outputs ===")

    if not feature_rows or not original_rows:
        print("No data to save.")
        return

    # --------- LABELS ---------
    label_rows = []
    for row in original_rows:
        label_rows.append({'anomaly_flag': row['anomaly_flag']})

    # --------- SAVE FEATURES ---------
    with open(OUTPUT_FEATURES_PATH, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=feature_rows[0].keys())
        writer.writeheader()
        writer.writerows(feature_rows)

    # --------- SAVE LABELS ---------
    with open(OUTPUT_LABELS_PATH, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['anomaly_flag'])
        writer.writeheader()
        writer.writerows(label_rows)

    print(f"Saved file: {OUTPUT_FEATURES_PATH}")
    print(f"Saved file: {OUTPUT_LABELS_PATH}")
    print(f"Number of records: {len(feature_rows)}")
    print(f"Number of features: {len(feature_rows[0])}")

    print("\nExample label record:")
    print(label_rows[0])

if __name__ == "__main__":
    rows = prepare_ml_input()
    rows = normalize_data(rows)
    rows = add_derived_features(rows)
    rows = add_temporal_features(rows)
    feature_rows = select_features(rows)
        
    save_outputs(feature_rows, rows)
