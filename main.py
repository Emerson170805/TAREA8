#!/usr/bin/env python3
from flask import Flask, render_template, Response, jsonify, request
import cv2
import numpy as np
import tensorflow as tf
import threading
import time
import random
import os
import base64
from datetime import datetime, timedelta
from collections import defaultdict, deque
from werkzeug.utils import secure_filename

app = Flask(__name__)

# === CONFIGURACIÓN ===
MODEL_PATH = "/home/emerson/Documentos/tarea7/TAREA8/keras_model.h5"
LABELS_PATH = "/home/emerson/Documentos/tarea7/TAREA8/labels.txt"
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}

# Configuración de uploads
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max

# Crear directorio de uploads si no existe
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Variables globales
camera = None
camera_running = False
model = None
labels = []
current_prediction = "Esperando..."
current_confidence = 0.0
current_class = ""
detection_count = 0
high_confidence_count = 0
frame_counter = 0
start_time = time.time()

# Estructuras para estadísticas avanzadas
detection_history = deque(maxlen=20)  # Historial de detecciones
class_detection_times = defaultdict(float)  # Tiempo total por clase
class_confidence_sum = defaultdict(float)  # Suma de confianzas por clase
class_detection_count = defaultdict(int)   # Conteo por clase
current_detection_start = None  # Inicio de detección actual
current_detected_class = None   # Clase actualmente detectada
trend_data = deque(maxlen=10)   # Datos de tendencia

def allowed_file(filename):
    """Verificar si el archivo tiene una extensión permitida"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def load_model():
    """Cargar modelo y etiquetas"""
    global model, labels
    try:
        model = tf.keras.models.load_model(MODEL_PATH, compile=False)
        with open(LABELS_PATH, "r") as f:
            raw_labels = [line.strip() for line in f.readlines()]
            labels = []
            for label in raw_labels:
                if ' ' in label:
                    labels.append(label.split(' ', 1)[1])
                else:
                    labels.append(label)
        print("🎯 Modelo cargado exitosamente")
        print(f"📊 Clases disponibles: {len(labels)}")
        for i, label in enumerate(labels):
            print(f"   {i}: {label}")
    except Exception as e:
        print(f"❌ Error cargando modelo: {e}")
        print("🔧 Usando modelo simulado para pruebas")
        labels = ["lechuza común", "pingüino emperador", "pico pubescente", 
                 "flamencos", "Clasjilguero norteamericanos", "abejaruco carmesí"]

def init_camera():
    """Inicializar cámara"""
    global camera
    try:
        camera = cv2.VideoCapture(0)
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1200)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 1200)
        camera.set(cv2.CAP_PROP_FPS, 30)
        return camera.isOpened()
    except Exception as e:
        print(f"❌ Error inicializando cámara: {e}")
        return False

def predict_image(image):
    """Realizar predicción en una imagen estática"""
    global detection_count, high_confidence_count
    
    if model is None:
        # Modo simulado para pruebas
        simulated_classes = ["lechuza común", "pingüino emperador", "pico pubescente", 
                           "flamencos", "Clasjilguero norteamericanos", "abejaruco carmesí"]
        confidence = random.uniform(0.1, 0.95)
        class_name = random.choice(simulated_classes)
        
        # Estadísticas generales
        detection_count += 1
        if confidence > 0.7:
            high_confidence_count += 1
        
        # Guardar en historial solo si es confiable
        if confidence > 0.5:
            detection_history.append({
                'timestamp': datetime.now().strftime("%H:%M:%S"),
                'class': class_name,
                'confidence': confidence,
                'confidence_percent': round(confidence * 100, 1),
                'type': 'image_upload'
            })
        
        return class_name, confidence, class_name
    
    try:
        # Preprocesamiento
        img = cv2.resize(image, (224, 224))
        img = np.asarray(img, dtype=np.float32).reshape(1, 224, 224, 3)
        img = (img / 127.5) - 1
        
        # Predicción
        prediction = model.predict(img, verbose=0)
        index = np.argmax(prediction)
        confidence = float(prediction[0][index])
        
        # Obtener nombre de clase
        class_name = labels[index] if index < len(labels) else f"Clase {index}"
        
        # Estadísticas generales
        detection_count += 1
        if confidence > 0.7:
            high_confidence_count += 1
        
        # Guardar en historial solo si es confiable
        if confidence > 0.5:
            detection_history.append({
                'timestamp': datetime.now().strftime("%H:%M:%S"),
                'class': class_name,
                'confidence': confidence,
                'confidence_percent': round(confidence * 100, 1),
                'type': 'image_upload'
            })
        
        return class_name, confidence, class_name
        
    except Exception as e:
        print(f"Error en predicción de imagen: {e}")
        return "Error", 0.0, ""

def update_class_statistics(class_name, confidence):
    """Actualizar estadísticas por clase"""
    global current_detection_start, current_detected_class, class_detection_times, class_confidence_sum, class_detection_count
    
    current_time = time.time()
    
    # Si cambió la clase detectada, calcular tiempo de la anterior
    if current_detected_class and current_detected_class != class_name and current_detection_start:
        time_elapsed = current_time - current_detection_start
        class_detection_times[current_detected_class] += time_elapsed
    
    # Si es una nueva detección confiable, iniciar timer
    if confidence > 0.5 and class_name != current_detected_class:
        current_detected_class = class_name
        current_detection_start = current_time
    
    # Actualizar estadísticas de confianza y conteo
    if confidence > 0.5:
        class_confidence_sum[class_name] += confidence
        class_detection_count[class_name] += 1

def predict_frame(frame):
    """Realizar predicción en el frame"""
    global detection_count, high_confidence_count, current_class
    
    if model is None:
        # Modo simulado para pruebas
        simulated_classes = ["lechuza común", "pingüino emperador", "pico pubescente", 
                           "flamencos", "Clasjilguero norteamericanos", "abejaruco carmesí"]
        confidence = random.uniform(0.1, 0.95)
        class_name = random.choice(simulated_classes)
        current_class = class_name
        
        # Actualizar estadísticas de clase
        update_class_statistics(class_name, confidence)
        
        # Estadísticas generales
        detection_count += 1
        if confidence > 0.7:
            high_confidence_count += 1
        
        # Guardar en historial solo si es confiable
        if confidence > 0.5:
            detection_history.append({
                'timestamp': datetime.now().strftime("%H:%M:%S"),
                'class': class_name,
                'confidence': confidence,
                'confidence_percent': round(confidence * 100, 1),
                'type': 'camera'
            })
            
            # Agregar a tendencias (cada 5 detecciones)
            if detection_count % 5 == 0:
                trend_data.append({
                    'time': datetime.now().strftime("%H:%M:%S"),
                    'count': random.randint(1, 10),
                    'class': class_name
                })
        
        return class_name, confidence, class_name
    
    try:
        # Preprocesamiento rápido
        img = cv2.resize(frame, (224, 224))
        img = np.asarray(img, dtype=np.float32).reshape(1, 224, 224, 3)
        img = (img / 127.5) - 1
        
        # Predicción
        prediction = model.predict(img, verbose=0)
        index = np.argmax(prediction)
        confidence = float(prediction[0][index])
        
        # Obtener nombre de clase
        class_name = labels[index] if index < len(labels) else f"Clase {index}"
        current_class = class_name
        
        # Actualizar estadísticas de clase
        update_class_statistics(class_name, confidence)
        
        # Estadísticas generales
        detection_count += 1
        if confidence > 0.7:
            high_confidence_count += 1
        
        # Guardar en historial solo si es confiable
        if confidence > 0.5:
            detection_history.append({
                'timestamp': datetime.now().strftime("%H:%M:%S"),
                'class': class_name,
                'confidence': confidence,
                'confidence_percent': round(confidence * 100, 1),
                'type': 'camera'
            })
            
            # Agregar a tendencias (cada 10 detecciones)
            if detection_count % 10 == 0:
                trend_data.append({
                    'time': datetime.now().strftime("%H:%M:%S"),
                    'count': class_detection_count[class_name],
                    'class': class_name
                })
        
        return class_name, confidence, class_name
        
    except Exception as e:
        print(f"Error en predicción: {e}")
        return "Error", 0.0, ""

def generate_frames():
    """Generar frames para streaming"""
    global camera_running, current_prediction, current_confidence, current_class, frame_counter
    
    while camera_running:
        success, frame = camera.read()
        if not success:
            break
        
        # Realizar predicción en CADA FRAME
        prediction, confidence, class_name = predict_frame(frame)
        current_prediction = prediction
        current_confidence = confidence
        current_class = class_name
        
        # Dibujar información en el frame
        confidence_percent = current_confidence * 100
        
        # Determinar color según confianza
        if confidence_percent > 70:
            color = (0, 255, 0)  # Verde
        elif confidence_percent > 50:
            color = (0, 255, 255)  # Amarillo
        else:
            color = (0, 0, 255)  # Rojo
        
        # Texto en el frame
        cv2.putText(frame, f"{current_class.upper()}", (10, 40), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
        cv2.putText(frame, f"{confidence_percent:.1f}%", (10, 80), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.putText(frame, f"Det: {detection_count}", (10, 120), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Codificar frame
        ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        frame = buffer.tobytes()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
        
        frame_counter += 1
        time.sleep(0.03)  # Controlar FPS

@app.route('/')
def index():
    """Página principal"""
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    """Streaming de video"""
    return Response(generate_frames(),
                   mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/start_camera')
def start_camera():
    """Iniciar cámara"""
    global camera_running, start_time
    if not camera_running:
        if init_camera():
            camera_running = True
            start_time = time.time()
            return jsonify({'status': 'success', 'message': 'Cámara iniciada correctamente'})
        else:
            return jsonify({'status': 'error', 'message': 'Error al iniciar cámara'})
    return jsonify({'status': 'info', 'message': 'Cámara ya está en ejecución'})

@app.route('/stop_camera')
def stop_camera():
    """Detener cámara"""
    global camera_running, camera, current_detection_start, current_detected_class
    if camera_running:
        camera_running = False
        
        # Calcular tiempo de la última detección
        if current_detected_class and current_detection_start:
            time_elapsed = time.time() - current_detection_start
            class_detection_times[current_detected_class] += time_elapsed
            current_detection_start = None
            current_detected_class = None
        
        if camera:
            camera.release()
            camera = None
        return jsonify({'status': 'success', 'message': 'Cámara detenida correctamente'})
    return jsonify({'status': 'info', 'message': 'Cámara ya está detenida'})

@app.route('/upload_image', methods=['POST'])
def upload_image():
    """Subir y procesar imagen"""
    try:
        if 'image' not in request.files:
            return jsonify({'status': 'error', 'message': 'No se encontró archivo de imagen'})
        
        file = request.files['image']
        
        if file.filename == '':
            return jsonify({'status': 'error', 'message': 'No se seleccionó ningún archivo'})
        
        if file and allowed_file(file.filename):
            # Leer imagen
            file_bytes = np.frombuffer(file.read(), np.uint8)
            image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            
            if image is None:
                return jsonify({'status': 'error', 'message': 'Error al decodificar la imagen'})
            
            # Realizar predicción
            class_name, confidence, _ = predict_image(image)
            confidence_percent = round(confidence * 100, 1)
            
            # Dibujar resultado en la imagen
            result_image = image.copy()
            color = (0, 255, 0) if confidence_percent > 70 else (0, 255, 255) if confidence_percent > 50 else (0, 0, 255)
            
            cv2.putText(result_image, f"{class_name.upper()}", (20, 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
            cv2.putText(result_image, f"Confianza: {confidence_percent}%", (20, 100), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            
            # Convertir imagen a base64 para enviar al frontend
            _, buffer = cv2.imencode('.jpg', result_image)
            image_base64 = base64.b64encode(buffer).decode('utf-8')
            
            return jsonify({
                'status': 'success',
                'message': 'Imagen procesada correctamente',
                'prediction': class_name,
                'confidence': confidence_percent,
                'image_data': f"data:image/jpeg;base64,{image_base64}",
                'type': 'image_upload'
            })
        else:
            return jsonify({'status': 'error', 'message': 'Tipo de archivo no permitido'})
            
    except Exception as e:
        print(f"Error procesando imagen: {e}")
        return jsonify({'status': 'error', 'message': f'Error procesando imagen: {str(e)}'})

@app.route('/get_stats')
def get_stats():
    """Obtener estadísticas en tiempo real"""
    global current_detection_start, current_detected_class
    
    # Calcular tiempo de detección actual si hay una activa
    current_detection_time = 0
    if current_detected_class and current_detection_start:
        current_detection_time = time.time() - current_detection_start
        # Actualizar el tiempo total temporalmente para mostrar en stats
        class_detection_times[current_detected_class] += current_detection_time
    
    confidence_percent = current_confidence * 100
    status = "high" if confidence_percent > 70 else "medium" if confidence_percent > 50 else "low"
    
    # Calcular métricas adicionales
    success_rate = detection_count > 0 and round((high_confidence_count / detection_count) * 100, 1) or 0
    uptime_seconds = int(time.time() - start_time)
    uptime_str = f"{uptime_seconds // 60:02d}:{uptime_seconds % 60:02d}"
    
    # Calcular confiabilidad promedio por clase
    class_reliability = {}
    for class_name in class_detection_count:
        if class_detection_count[class_name] > 0:
            avg_confidence = class_confidence_sum[class_name] / class_detection_count[class_name]
            class_reliability[class_name] = round(avg_confidence * 100, 1)
    
    stats = {
        'prediction': current_prediction,
        'class_name': current_class,
        'confidence': round(confidence_percent, 1),
        'status': status,
        'total_detections': detection_count,
        'high_confidence_detections': high_confidence_count,
        'detection_history': list(detection_history)[-8:],  # Últimas 8 detecciones
        'camera_status': 'active' if camera_running else 'inactive',
        'current_time': datetime.now().strftime("%H:%M:%S"),
        'success_rate': success_rate,
        'uptime': uptime_str,
        'frames_processed': frame_counter,
        'average_accuracy': round(confidence_percent, 1),
        
        # Nuevas estadísticas de clases
        'class_detection_times': {k: round(v, 1) for k, v in class_detection_times.items()},
        'class_detection_count': dict(class_detection_count),
        'class_reliability': class_reliability,
        'current_detection_time': round(current_detection_time, 1),
        'current_detected_class': current_detected_class
    }
    
    # Revertir el tiempo temporal agregado
    if current_detected_class and current_detection_start:
        class_detection_times[current_detected_class] -= current_detection_time
    
    return jsonify(stats)

@app.route('/get_chart_data')
def get_chart_data():
    """Obtener datos para gráficos"""
    # Datos para gráfico de distribución de confianza
    confidence_ranges = {
        'Alta (>70%)': 0,
        'Media (50-70%)': 0,
        'Baja (<50%)': 0
    }
    
    for detection in detection_history:
        conf = detection['confidence_percent']
        if conf > 70:
            confidence_ranges['Alta (>70%)'] += 1
        elif conf > 50:
            confidence_ranges['Media (50-70%)'] += 1
        else:
            confidence_ranges['Baja (<50%)'] += 1
    
    # Datos para gráfico de clases detectadas (tiempo y cantidad)
    class_stats = {}
    for class_name in set(list(class_detection_count.keys()) + list(class_detection_times.keys())):
        class_stats[class_name] = {
            'detection_count': class_detection_count.get(class_name, 0),
            'total_time': round(class_detection_times.get(class_name, 0), 1),
            'reliability': class_confidence_sum.get(class_name, 0) / max(1, class_detection_count.get(class_name, 1)) * 100
        }
    
    # Datos para gráfico de tendencias (últimos 10 puntos)
    trend_counts = [item['count'] for item in list(trend_data)[-10:]]
    trend_labels = [item['time'] for item in list(trend_data)[-10:]]
    
    # Si no hay datos de tendencia, generar algunos de ejemplo
    if not trend_counts:
        trend_counts = [random.randint(1, 15) for _ in range(6)]
        trend_labels = [f"-{i}" for i in range(5, -1, -1)]
    
    chart_data = {
        'confidence_ranges': confidence_ranges,
        'class_stats': class_stats,
        'trend_counts': trend_counts,
        'trend_labels': trend_labels,
        'total_detections': detection_count,
        'frame_rate': round(frame_counter / max(1, (time.time() - start_time)), 1)
    }
    
    return jsonify(chart_data)

@app.route('/reset_stats')
def reset_stats():
    """Reiniciar estadísticas"""
    global detection_count, high_confidence_count, detection_history, frame_counter, start_time
    global class_detection_times, class_confidence_sum, class_detection_count, current_detection_start, current_detected_class, trend_data
    
    detection_count = 0
    high_confidence_count = 0
    detection_history.clear()
    frame_counter = 0
    start_time = time.time()
    
    # Reiniciar estadísticas de clases
    class_detection_times.clear()
    class_confidence_sum.clear()
    class_detection_count.clear()
    current_detection_start = None
    current_detected_class = None
    trend_data.clear()
    
    return jsonify({'status': 'success', 'message': 'Estadísticas reiniciadas correctamente'})

# Manejo de errores
@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Endpoint no encontrado'}), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({'error': 'Error interno del servidor'}), 500

if __name__ == '__main__':
    # Cargar modelo al iniciar
    load_model()
    
    # Configuraciones del servidor
    print("🚀 Iniciando servidor web en http://localhost:5000")
    print("📊 Dashboard disponible en la raíz del servidor")
    print("🎯 Sistema de detección listo")
    print("📈 Estadísticas de clases y tendencias activadas")
    print("🖼️  Subida de imágenes habilitada")
    print("💡 Presiona Ctrl+C para detener el servidor")
    
    # Ejecutar aplicación
    try:
        app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
    except KeyboardInterrupt:
        print("\n🛑 Servidor detenido por el usuario")
    except Exception as e:
        print(f"❌ Error ejecutando el servidor: {e}")
    finally:
        # Limpiar recursos
        if camera_running and camera:
            camera.release()
        print("👋 Servidor finalizado")