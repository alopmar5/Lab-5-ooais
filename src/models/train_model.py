import csv
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import accuracy_score, confusion_matrix


BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FEATURES_PATH = os.path.join(BASE_DIR, "data", "processed", "model_features.csv")
LABELS_PATH = os.path.join(BASE_DIR, "data", "processed", "model_labels.csv")
MODEL_OUTPUT_PATH = os.path.join(BASE_DIR, "results", "decision_tree_model.joblib")
EVAL_OUTPUT_PATH = os.path.join(BASE_DIR, "results", "model_evaluation.txt")
REPORT_OUTPUT_PATH = os.path.join(BASE_DIR, "reports", "model_training_summary.txt")



def train_model():
    print("=== Machine Learning: Loading Feature Dataset ===")
    
    if not os.path.exists(FEATURES_PATH):
        print(f"Error: No se encuentra el archivo {FEATURES_PATH}")
        return

    features = []
    column_names = []

    with open(FEATURES_PATH, 'r') as f:
        reader = csv.DictReader(f)
        column_names = reader.fieldnames
        for row in reader:
            features.append(row)

    print(f"Input file: {FEATURES_PATH}")
    print(f"Records loaded: {len(features)}")
    print(f"Columns: {column_names}")
    

    print("=== Machine Learning: Preparing Features and Target ===")

    if not os.path.exists(FEATURES_PATH):
        print(f"Error: No se encuentra el archivo {LABELS_PATH}")
        return

    y = []

    with open(LABELS_PATH,'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            y.append(int(row['anomaly_flag']))

    X = []

    for record in features:
        sample = [float(val) for val in record.values()]
        X.append(sample)
        
    print(f"Number of samples in X: {len(X)}")
    print(f"Number of labels in y: {len(y)}")
    target_values = sorted(list(set(y)))
    print(f"Target values detected: {target_values}")


    print("=== Machine Learning: Train/Test Split ===")


    X_train, X_test, y_train, y_test = train_test_split( X, y, test_size=0.2, random_state=42) 
    
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")

    print("=== Machine Learning: Model Training ===")

    model = DecisionTreeClassifier()
    model.fit(X_train, y_train)

    print(f"Model: DecisionTreeClassifier")
    print(f"Training completed successfully")

    
    print("=== Machine Learning: Prediction ===")

    predictions = model.predict(X_test)

    print(f"Predictions generated for test set.")
    print(f"Number of predictions: {len(predictions)}")
    print(f"Example predictions: {predictions[:5].tolist()}")

    print("=== Machine Learning: Evaluation ===")

    accuracy = accuracy_score(y_test, predictions)
    conf_matrix = confusion_matrix(y_test, predictions)

    print(f"Accuracy: {accuracy:.2f}")
    print(f"Confusion Matrix:")
    print(conf_matrix)

    print("\n=== Machine Learning: Saving and Inspecting Model ===")
    os.makedirs(os.path.dirname(MODEL_OUTPUT_PATH), exist_ok=True)
    joblib.dump(model, MODEL_OUTPUT_PATH)
    print(f"Saved model: {MODEL_OUTPUT_PATH}")
    print(f"Model type: {type(model).__name__}")
    print(f"Tree depth: {model.get_depth()}")
    print(f"Number of leaves: {model.get_n_leaves()}")
    print("\nDecision Tree Rules:")
    tree_rules = export_text(model, feature_names=column_names)
    print(tree_rules)

    print("\n=== Machine Learning: Saving Evaluation Results ===")
    with open(EVAL_OUTPUT_PATH, 'w') as f:
        f.write("OOAIS Model Evaluation\n=======\n")
        f.write(f"Model: {type(model).__name__}\n")
        f.write(f"Training samples: {len(X_train)}\n")
        f.write(f"Test samples: {len(X_test)}\n")
        f.write(f"Accuracy: {accuracy:.4f}\n")
        f.write(f"Confusion Matrix:\n{conf_matrix}\n")
    print(f"Saved file: {EVAL_OUTPUT_PATH}")

    print("\n=== Machine Learning: Saving Training Report ===")
    os.makedirs(os.path.dirname(REPORT_OUTPUT_PATH), exist_ok=True)
    with open(REPORT_OUTPUT_PATH, 'w') as f:
        f.write("OOAIS Model Training Summary\n")
        f.write(f"Input datasets:\n- {FEATURES_PATH}\n- {LABELS_PATH}\n\n")
        f.write(f"Dataset statistics:\nNumber of samples: {len(X)}\nNumber of features: {len(column_names)}\n\n")
        f.write(f"Model: {type(model).__name__}\n\n")
        f.write(f"Train/Test split:\nTraining samples: {len(X_train)}\nTest samples: {len(X_test)}\n\n")
        f.write(f"Evaluation summary:\nAccuracy: {accuracy:.4f}\nConfusion Matrix:\n{conf_matrix}\n")
    print(f"Saved file: {REPORT_OUTPUT_PATH}")



if __name__ == "__main__":
    train_model()
