import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Cargar el modelo entrenado
model = load_model(r"C:\Users\rogel\Downloads\Platzi\Curso de Redes Neuronales Convolucionales\mask_detector_faces.keras")

# Cargar el clasificador Haar para detectar rostros
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# Inicializar la cámara
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Convertir a escala de grises para detección de rostros
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detectar rostros
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

    for (x, y, w, h) in faces:
        # Recortar el rostro
        face_img = frame[y:y+h, x:x+w]
        face_resized = cv2.resize(face_img, (150, 150))
        face_normalized = face_resized / 255.0
        face_input = np.expand_dims(face_normalized, axis=0)

        # Predicción
        prediction = model.predict(face_input)[0][0]
        label = "Con cubrebocas" if prediction >= 0.5 else "Sin cubrebocas"
        color = (0, 255, 0) if prediction >= 0.5 else (0, 0, 255)

        # Dibujar rectángulo y etiqueta
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

    # Mostrar el frame
    cv2.imshow("Detección de cubrebocas", frame)

    # Salir con la tecla 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Liberar recursos
cap.release()
cv2.destroyAllWindows()
