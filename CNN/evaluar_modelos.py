import tensorflow as tf
from tensorflow.keras.preprocessing import image_dataset_from_directory
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
from pathlib import Path
import datetime

def evaluar_modelo(nombre_modelo, ruta_modelo, ruta_dataset, archivo_resultados):
    print(f"\n=== Evaluando {nombre_modelo} ===")
    print(f"Ruta de dataset usada: {ruta_dataset}")

    # Detectar clases del dataset
    dataset_path = Path(ruta_dataset)
    class_names = sorted([d.name for d in dataset_path.iterdir() if d.is_dir()])
    print(f"Clases detectadas: {class_names}")

    # Cargar dataset
    dataset = image_dataset_from_directory(
        dataset_path,
        image_size=(224, 224),
        batch_size=32,
        shuffle=False
    )
    print(f"Clases usadas por TensorFlow: {dataset.class_names}")

    # Cargar modelo
    model = tf.keras.models.load_model(ruta_modelo)

    # Obtener predicciones
    y_true = np.concatenate([y for _, y in dataset], axis=0)
    y_true = np.argmax(y_true, axis=1) if y_true.ndim > 1 else y_true

    y_pred_probs = model.predict(dataset)
    y_pred = np.argmax(y_pred_probs, axis=1)

    # Generar reporte
    reporte = classification_report(y_true, y_pred, target_names=class_names, zero_division=0)
    matriz_conf = confusion_matrix(y_true, y_pred)

    # Guardar resultados
    with open(archivo_resultados, "a", encoding="utf-8") as f:
        f.write(f"\n=== {nombre_modelo} ===\n")
        f.write(f"Fecha y hora: {datetime.datetime.now()}\n")
        f.write("Clases detectadas: " + ", ".join(class_names) + "\n\n")
        f.write("=== Reporte de Clasificación ===\n")
        f.write(reporte + "\n")
        f.write("=== Matriz de Confusión ===\n")
        f.write(str(matriz_conf) + "\n")
        f.write("="*60 + "\n")

    print("Resultados guardados en", archivo_resultados)

if __name__ == "__main__":
    resultados_file = "resultados_modelos.txt"

    # Evaluar modelo 1 (Administrador / Usuario)
    evaluar_modelo(
        "reconocimiento_facial",
        "CNN\modelo_reconocimiento_facial.h5",
        "CNN/dataset",
        resultados_file
    )

    # Evaluar modelo 2 (usuarios individuales)
    evaluar_modelo(
        "reconocimiento_personas",
        "CNN\modelo_identificador_usuarios.h5",
        "CNN/dataset_usuarios",
        resultados_file
    )
