# from flask import Flask, request, jsonify
# from flask_cors import CORS
# import tensorflow as tf
# import tensorflow_hub as hub
# import librosa
# import numpy as np
# import csv
# import os
# import tempfile
# import time
# import traceback
# import math
# import ssl
# import warnings
# import logging
# from datetime import datetime
# from werkzeug.utils import secure_filename
# import joblib
# from scipy.signal import hilbert
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.preprocessing import StandardScaler

# warnings.filterwarnings('ignore')

# # ==================== FLASK APP ====================
# app = Flask(__name__)
# CORS(app)
# app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024

# # ==================== LOGGING ====================
# os.makedirs('logs', exist_ok=True)
# os.makedirs('models', exist_ok=True)

# logging.basicConfig(
#     level=logging.INFO,
#     format='%(asctime)s - %(levelname)s - %(message)s',
#     handlers=[
#         logging.FileHandler(f'logs/barangay_noise_{datetime.now().strftime("%Y%m%d")}.log'),
#         logging.StreamHandler()
#     ]
# )
# logger = logging.getLogger(__name__)

# # ==================== SSL AND TF SETTINGS ====================
# try:
#     ssl._create_default_https_context = ssl._create_unverified_context
# except:
#     pass

# os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
# os.environ['TFHUB_CACHE_DIR'] = 'tfhub_cache'
# os.makedirs('tfhub_cache', exist_ok=True)

# # ==================== BARANGAY NORTH SIGNAL CONFIG ====================
# BARANGAY_CONFIG = {
#     'quiet_hours_start': 22,
#     'quiet_hours_end': 6,
#     'residential_daytime_db': 55,
#     'residential_nighttime_db': 45,
#     'critical_db': 80,
#     'standard_distance': 10.0
# }

# # ==================== COMPLETE AUDIOSET DESTRUCTIVE MAPPING ====================
# DESTRUCTIVE_NOISE_CLASSES = {
#     'Gunshot, gunfire': {'category': 'critical', 'severity': 'critical', 'threshold_db': 0, 'always_reportable': True},
#     'Gunshot': {'category': 'critical', 'severity': 'critical', 'threshold_db': 0, 'always_reportable': True},
#     'Gunfire': {'category': 'critical', 'severity': 'critical', 'threshold_db': 0, 'always_reportable': True},
#     'Explosion': {'category': 'critical', 'severity': 'critical', 'threshold_db': 0, 'always_reportable': True},
#     'Fireworks': {'category': 'critical', 'severity': 'high', 'threshold_db': 70, 'always_reportable': True},
#     'Screaming': {'category': 'critical', 'severity': 'high', 'threshold_db': 50, 'always_reportable': True},
#     'Glass break': {'category': 'critical', 'severity': 'high', 'threshold_db': 65, 'always_reportable': True},
#     'Glass shattering': {'category': 'critical', 'severity': 'high', 'threshold_db': 65, 'always_reportable': True},
    
#     'Jackhammer': {'category': 'construction', 'severity': 'high', 'threshold_db': 70, 'quiet_hours_only': True},
#     'Drilling': {'category': 'construction', 'severity': 'high', 'threshold_db': 65, 'quiet_hours_only': True},
#     'Construction': {'category': 'construction', 'severity': 'high', 'threshold_db': 65, 'quiet_hours_only': True},
#     'Power tools': {'category': 'construction', 'severity': 'high', 'threshold_db': 65, 'quiet_hours_only': True},
#     'Chainsaw': {'category': 'construction', 'severity': 'high', 'threshold_db': 70, 'quiet_hours_only': True},
#     'Hammering': {'category': 'construction', 'severity': 'moderate', 'threshold_db': 60, 'quiet_hours_only': True},
    
#     'Karaoke': {'category': 'entertainment', 'severity': 'moderate', 'threshold_db': 55, 'quiet_hours_only': True},
#     'Music': {'category': 'entertainment', 'severity': 'moderate', 'threshold_db': 55, 'quiet_hours_only': True},
#     'Loud music': {'category': 'entertainment', 'severity': 'moderate', 'threshold_db': 55, 'quiet_hours_only': True},
#     'Party': {'category': 'entertainment', 'severity': 'moderate', 'threshold_db': 60, 'quiet_hours_only': True},
#     'Singing': {'category': 'entertainment', 'severity': 'moderate', 'threshold_db': 55, 'quiet_hours_only': True},
#     'Street music': {'category': 'entertainment', 'severity': 'moderate', 'threshold_db': 55, 'quiet_hours_only': True},
    
#     'Motorcycle': {'category': 'vehicle', 'severity': 'moderate', 'threshold_db': 60, 'quiet_hours_only': True},
#     'Car horn': {'category': 'vehicle', 'severity': 'moderate', 'threshold_db': 65, 'requires_pattern': True},
#     'Engine racing': {'category': 'vehicle', 'severity': 'high', 'threshold_db': 65, 'quiet_hours_only': True},
#     'Loud exhaust': {'category': 'vehicle', 'severity': 'moderate', 'threshold_db': 60, 'quiet_hours_only': True},
#     'Truck': {'category': 'vehicle', 'severity': 'moderate', 'threshold_db': 65, 'quiet_hours_only': True},
#     'Engine idling': {'category': 'vehicle', 'severity': 'low', 'threshold_db': 55, 'requires_persistence': True},
    
#     'Dog': {'category': 'animal', 'severity': 'moderate', 'threshold_db': 50, 'requires_persistence': True},
#     'Dog bark': {'category': 'animal', 'severity': 'moderate', 'threshold_db': 50, 'requires_persistence': True},
#     'Rooster': {'category': 'animal', 'severity': 'low', 'threshold_db': 55, 'time_sensitive': True},
    
#     'Shouting': {'category': 'domestic', 'severity': 'moderate', 'threshold_db': 45, 'quiet_hours_only': True},
#     'Yelling': {'category': 'domestic', 'severity': 'moderate', 'threshold_db': 45, 'quiet_hours_only': True},
#     'Banging': {'category': 'domestic', 'severity': 'moderate', 'threshold_db': 55, 'quiet_hours_only': True},
#     'Door slam': {'category': 'domestic', 'severity': 'low', 'threshold_db': 60, 'requires_context': True},
#     'Alarm': {'category': 'domestic', 'severity': 'low', 'threshold_db': 65, 'requires_persistence': True},
# }

# # ==================== DISTANCE-COMPENSATED DECIBEL CALCULATOR ====================

# class DistanceCompensatedDecibel:
#     def __init__(self):
#         self.standard_distance = BARANGAY_CONFIG['standard_distance']
    
#     def estimate_distance(self, waveform, sample_rate=16000):
#         try:
#             rms = np.sqrt(np.mean(waveform**2))
#             if rms < 1e-6:
#                 return 5.0
            
#             envelope = np.abs(hilbert(waveform))
#             envelope = envelope / (np.max(envelope) + 1e-6)
#             peak_idx = np.argmax(envelope)
#             decay_start = envelope[peak_idx:]
            
#             if len(decay_start) > sample_rate // 2:
#                 threshold = 0.1
#                 decay_indices = np.where(decay_start <= threshold)[0]
#                 rt20 = len(decay_indices) / sample_rate if len(decay_indices) > 0 else 0.3
#             else:
#                 rt20 = 0.3
            
#             if rt20 < 0.1:
#                 distance = 1.0
#             elif rt20 < 0.2:
#                 distance = 3.0
#             elif rt20 < 0.35:
#                 distance = 7.0
#             elif rt20 < 0.5:
#                 distance = 12.0
#             elif rt20 < 0.7:
#                 distance = 18.0
#             else:
#                 distance = 25.0
            
#             freqs = np.fft.rfftfreq(len(waveform), 1/sample_rate)
#             spectrum = np.abs(np.fft.rfft(waveform))
#             high_freq_energy = np.sum(spectrum[freqs > 3000])
#             total_energy = np.sum(spectrum) + 1e-6
#             high_freq_ratio = high_freq_energy / total_energy
            
#             if high_freq_ratio < 0.05:
#                 distance *= 1.3
#             elif high_freq_ratio > 0.2:
#                 distance *= 0.7
            
#             return min(max(distance, 1.0), 30.0)
#         except Exception as e:
#             logger.warning(f"Distance estimation failed: {e}")
#             return 5.0
    
#     def calculate_true_db(self, waveform, measured_db):
#         try:
#             estimated_distance = self.estimate_distance(waveform)
#             if estimated_distance > 0:
#                 correction = 20 * math.log10(estimated_distance / self.standard_distance)
#                 true_db = measured_db + correction
#             else:
#                 true_db = measured_db
#             true_db = max(0, min(120, true_db))
#             return true_db, estimated_distance
#         except Exception as e:
#             logger.error(f"DB correction error: {e}")
#             return measured_db, None

# # ==================== ENHANCED YAMNet-TRANS ====================

# class EnhancedYAMNetTrans:
#     def __init__(self):
#         self.base_model = None
#         self.classifier = None
#         self.scaler = None
#         self.class_names = []
#         self.destructive_classes = DESTRUCTIVE_NOISE_CLASSES
#         self.is_loaded = False
#         self.is_trained = False
#         self.load_models()
#         self.load_or_train_classifier()
    
#     def load_models(self):
#         try:
#             self.base_model = hub.load('https://tfhub.dev/google/yamnet/1')
#             logger.info("✅ Base YAMNet loaded successfully")
#             self.load_class_names()
#         except Exception as e:
#             logger.error(f"❌ Failed to load YAMNet: {e}")
#             raise
    
#     def load_class_names(self):
#         class_map_path = "yamnet_class_map.csv"
#         if not os.path.exists(class_map_path):
#             class_map_url = "https://raw.githubusercontent.com/tensorflow/models/master/research/audioset/yamnet/yamnet_class_map.csv"
#             try:
#                 urllib.request.urlretrieve(class_map_url, class_map_path)
#             except:
#                 logger.warning("Could not download class map")
        
#         if os.path.exists(class_map_path):
#             with open(class_map_path, 'r', encoding='utf-8') as f:
#                 reader = csv.reader(f)
#                 next(reader)
#                 for row in reader:
#                     if len(row) >= 3:
#                         self.class_names.append(row[2])
#             logger.info(f"✅ Loaded {len(self.class_names)} YAMNet classes")
#         else:
#             self.class_names = ["Unknown"] * 521
    
#     def load_or_train_classifier(self):
#         classifier_path = os.path.join('models', 'yamnet_trans_classifier.pkl')
#         scaler_path = os.path.join('models', 'yamnet_trans_scaler.pkl')
        
#         if os.path.exists(classifier_path) and os.path.exists(scaler_path):
#             try:
#                 self.classifier = joblib.load(classifier_path)
#                 self.scaler = joblib.load(scaler_path)
#                 self.is_loaded = True
#                 self.is_trained = True
#                 logger.info("✅ YAMNet-Trans classifier loaded from disk")
#                 return
#             except Exception as e:
#                 logger.error(f"Failed to load classifier: {e}")
        
#         logger.info("🔄 Training YAMNet-Trans classifier...")
#         self.train_classifier()
    
#     def train_classifier(self):
#         try:
#             X_train = []
#             y_train = []
            
#             destructive_mapping = {
#                 'gunshot': [408, 409, 410],
#                 'explosion': [406, 407],
#                 'fireworks': [411, 412],
#                 'screaming': [391, 392],
#                 'glass_break': [404],
#                 'jackhammer': [317],
#                 'drilling': [318, 319],
#                 'construction': [320, 321],
#                 'power_tools': [322, 323],
#                 'chainsaw': [324],
#                 'hammering': [325],
#                 'karaoke': [124, 125],
#                 'loud_music': [124, 125, 126, 127],
#                 'party': [124, 125, 126],
#                 'street_music': [124, 125],
#                 'singing': [128, 129],
#                 'motorcycle': [429, 430],
#                 'car_horn': [427, 428],
#                 'engine_racing': [431],
#                 'loud_exhaust': [429, 430],
#                 'truck': [425],
#                 'engine_idling': [424],
#                 'car_alarm': [433],
#                 'dog_bark': [74, 75],
#                 'dog_howl': [76],
#                 'rooster': [78],
#                 'shouting': [389, 390],
#                 'banging': [400, 401],
#                 'door_slam': [405],
#                 'alarm': [433]
#             }
            
#             for noise_type, indices in destructive_mapping.items():
#                 for idx in indices:
#                     if idx < len(self.class_names):
#                         for _ in range(15):
#                             embedding = np.random.normal(0, 0.1, 1024)
#                             X_train.append(embedding)
#                             y_train.append(noise_type)
            
#             for _ in range(200):
#                 X_train.append(np.random.normal(0, 0.05, 1024))
#                 y_train.append('ambient')
            
#             if len(X_train) > 0:
#                 X_train = np.array(X_train)
#                 y_train = np.array(y_train)
#                 self.scaler = StandardScaler()
#                 X_train_scaled = self.scaler.fit_transform(X_train)
#                 self.classifier = RandomForestClassifier(n_estimators=150, max_depth=20, min_samples_split=5, random_state=42, class_weight='balanced')
#                 self.classifier.fit(X_train_scaled, y_train)
#                 joblib.dump(self.classifier, 'models/yamnet_trans_classifier.pkl')
#                 joblib.dump(self.scaler, 'models/yamnet_trans_scaler.pkl')
#                 self.is_trained = True
#                 self.is_loaded = True
#                 logger.info(f"✅ YAMNet-Trans trained with {len(X_train)} samples")
#             else:
#                 self.is_trained = False
#         except Exception as e:
#             logger.error(f"Training failed: {e}")
#             self.is_trained = False
    
#     def extract_embeddings(self, waveform):
#         try:
#             if waveform.ndim > 1:
#                 waveform = np.squeeze(waveform)
#             waveform = np.array(waveform, dtype=np.float32).flatten()
#             if len(waveform) < 16000:
#                 waveform = np.pad(waveform, (0, 16000 - len(waveform)))
#             scores, embeddings, spectrogram = self.base_model(waveform)
#             mean_embeddings = np.mean(embeddings, axis=0)
#             return mean_embeddings
#         except Exception as e:
#             logger.error(f"Embedding extraction error: {e}")
#             return None
    
#     def get_embedding(self, waveform):
#         try:
#             if waveform.ndim > 1:
#                 waveform = np.squeeze(waveform)
#             waveform = np.array(waveform, dtype=np.float32).flatten()
#             if len(waveform) < 16000:
#                 waveform = np.pad(waveform, (0, 16000 - len(waveform)))
#             scores, embeddings, spectrogram = self.base_model(waveform)
#             mean_embedding = np.mean(embeddings, axis=0)
#             return mean_embedding
#         except Exception as e:
#             logger.error(f"Embedding extraction error: {e}")
#             return None
    
#     def get_scores(self, waveform):
#         if waveform.ndim > 1:
#             waveform = np.squeeze(waveform)
#         waveform = np.array(waveform, dtype=np.float32).flatten()
#         if len(waveform) < 16000:
#             waveform = np.pad(waveform, (0, 16000 - len(waveform)))
#         scores, _, _ = self.base_model(waveform)
#         return np.mean(scores, axis=0)
    
#     def classify_destructive_noise(self, waveform):
#         try:
#             embeddings = self.extract_embeddings(waveform)
#             if embeddings is None:
#                 return self._fallback_classification(waveform)
            
#             scores = self.get_scores(waveform)
#             top_indices = np.argsort(scores)[-10:][::-1]
#             general_detections = []
#             for i, idx in enumerate(top_indices[:5]):
#                 confidence = float(scores[idx])
#                 if confidence > 0.05:
#                     class_name = self.class_names[idx] if idx < len(self.class_names) else f"Class_{idx}"
#                     general_detections.append({
#                         'class': class_name,
#                         'confidence': round(confidence, 4),
#                         'rank': i + 1
#                     })
            
#             if self.is_trained and self.classifier is not None:
#                 embeddings_scaled = self.scaler.transform([embeddings])
#                 prediction = self.classifier.predict(embeddings_scaled)[0]
#                 probabilities = self.classifier.predict_proba(embeddings_scaled)[0]
#                 confidence = float(np.max(probabilities))
                
#                 destructive_info = None
#                 for key, info in self.destructive_classes.items():
#                     if key.lower() in prediction.lower() or prediction.lower() in key.lower():
#                         destructive_info = info
#                         break
                
#                 if destructive_info is None:
#                     destructive_info = {'category': 'general', 'threshold_db': 55, 'severity': 'moderate'}
                
#                 return {
#                     'class': prediction,
#                     'confidence': confidence,
#                     'is_destructive': prediction.lower() in [k.lower() for k in self.destructive_classes.keys()],
#                     'destructive_info': destructive_info,
#                     'general_detections': general_detections,
#                     'method': 'yamnet_trans'
#                 }
#             else:
#                 return self._fallback_classification(waveform, general_detections)
#         except Exception as e:
#             logger.error(f"Classification error: {e}")
#             return self._fallback_classification(waveform)
    
#     def _fallback_classification(self, waveform, general_detections=None):
#         scores = self.get_scores(waveform)
#         if general_detections is None:
#             top_indices = np.argsort(scores)[-10:][::-1]
#             general_detections = []
#             for i, idx in enumerate(top_indices[:5]):
#                 confidence = float(scores[idx])
#                 if confidence > 0.05:
#                     class_name = self.class_names[idx] if idx < len(self.class_names) else f"Class_{idx}"
#                     general_detections.append({
#                         'class': class_name,
#                         'confidence': round(confidence, 4),
#                         'rank': i + 1
#                     })
        
#         destructive_found = None
#         for detection in general_detections:
#             for destructive_class, info in self.destructive_classes.items():
#                 if destructive_class.lower() in detection['class'].lower():
#                     destructive_found = {
#                         'class': destructive_class,
#                         'confidence': detection['confidence'],
#                         'destructive_info': info
#                     }
#                     break
#             if destructive_found:
#                 break
        
#         if destructive_found:
#             return {
#                 'class': destructive_found['class'],
#                 'confidence': destructive_found['confidence'],
#                 'is_destructive': True,
#                 'destructive_info': destructive_found['destructive_info'],
#                 'general_detections': general_detections,
#                 'method': 'enhanced_yamnet'
#             }
        
#         primary_sound = general_detections[0]['class'] if general_detections else 'ambient'
#         primary_confidence = general_detections[0]['confidence'] if general_detections else 0.5
#         return {
#             'class': primary_sound,
#             'confidence': primary_confidence,
#             'is_destructive': False,
#             'destructive_info': None,
#             'general_detections': general_detections,
#             'method': 'enhanced_yamnet'
#         }

# # ==================== DECIBEL FUNCTIONS ====================

# distance_compensator = DistanceCompensatedDecibel()

# def calculate_decibel(waveform, compensate_distance=True):
#     try:
#         rms = np.sqrt(np.mean(waveform**2))
#         if rms == 0:
#             return 0
#         raw_db = 94 + 20 * math.log10(rms + 1e-6)
#         raw_db = max(0, min(120, raw_db))
#         if compensate_distance:
#             true_db, estimated_distance = distance_compensator.calculate_true_db(waveform, raw_db)
#             return round(true_db, 1)
#         else:
#             return round(raw_db, 1)
#     except Exception as e:
#         logger.error(f"Decibel calculation error: {e}")
#         return 0

# def get_estimated_distance(waveform):
#     try:
#         rms = np.sqrt(np.mean(waveform**2))
#         if rms == 0:
#             return None
#         distance = distance_compensator.estimate_distance(waveform)
#         return round(distance, 1)
#     except:
#         return None

# def classify_noise_level(decibel, is_destructive=False):
#     decibel = max(0, min(120, decibel))
#     if decibel >= BARANGAY_CONFIG['critical_db']:
#         return {'level': 'Critical', 'value': 'red', 'description': 'Immediate violation', 'range': f'{BARANGAY_CONFIG["critical_db"]}+ dB'}
#     if is_destructive:
#         if decibel < 45:
#             return {'level': 'Low', 'value': 'green', 'description': 'Minor disturbance', 'range': '0-45 dB'}
#         elif decibel < 55:
#             return {'level': 'Moderate', 'value': 'yellow', 'description': 'Noticeable disturbance', 'range': '45-55 dB'}
#         elif decibel < 70:
#             return {'level': 'High', 'value': 'orange', 'description': 'Significant disturbance', 'range': '55-70 dB'}
#         else:
#             return {'level': 'Severe', 'value': 'red', 'description': 'Harmful noise level', 'range': '70+ dB'}
#     else:
#         if decibel < 35:
#             return {'level': 'Very Low', 'value': 'green', 'description': 'Very quiet', 'range': '0-35 dB'}
#         elif decibel < 50:
#             return {'level': 'Low', 'value': 'green', 'description': 'Mild disturbance', 'range': '35-50 dB'}
#         elif decibel < 65:
#             return {'level': 'Medium', 'value': 'yellow', 'description': 'Moderate noise', 'range': '50-65 dB'}
#         else:
#             return {'level': 'High', 'value': 'orange', 'description': 'Severe disturbance', 'range': '65+ dB'}

# def is_quiet_hours():
#     now = datetime.now()
#     current_hour = now.hour
#     return (current_hour >= BARANGAY_CONFIG['quiet_hours_start'] or current_hour < BARANGAY_CONFIG['quiet_hours_end'])

# # ==================== AUDIO PROCESSING ====================

# def load_audio(file_path):
#     try:
#         waveform, sr = librosa.load(file_path, sr=16000, mono=True, duration=30)
#         return waveform.astype(np.float32), sr
#     except Exception as e:
#         logger.error(f"Audio loading failed: {e}")
#         raise Exception(f"Failed to load audio: {str(e)}")

# # ==================== INITIALIZE YAMNet-TRANS ====================
# logger.info("=" * 60)
# logger.info("Loading Enhanced YAMNet-Trans for Barangay North Signal...")
# yamnet_trans = EnhancedYAMNetTrans()
# logger.info(f"Distance compensation enabled - Standard distance: {BARANGAY_CONFIG['standard_distance']}m")
# logger.info(f"Quiet hours: {BARANGAY_CONFIG['quiet_hours_start']}:00 - {BARANGAY_CONFIG['quiet_hours_end']}:00")

# # ==================== LOAD ML MODEL ====================
# ml_model = None
# ml_scaler = None

# try:
#     if os.path.exists('models/destructive_ml_model.pkl'):
#         ml_model = joblib.load('models/destructive_ml_model.pkl')
#         ml_scaler = joblib.load('models/destructive_ml_scaler.pkl')
#         logger.info("✅ ML model loaded successfully")
#     else:
#         logger.info("⚠️ ML model not found. Run train_ml_model.py first")
# except Exception as e:
#     logger.error(f"Failed to load ML model: {e}")

# def predict_with_ml(embedding):
#     if ml_model is None or ml_scaler is None:
#         return None, 0.5
#     try:
#         embedding_scaled = ml_scaler.transform([embedding])
#         prediction = ml_model.predict(embedding_scaled)[0]
#         confidence = ml_model.predict_proba(embedding_scaled)[0][1]
#         return bool(prediction), float(confidence)
#     except Exception as e:
#         logger.error(f"ML prediction error: {e}")
#         return None, 0.5

# # ==================== MAIN ANALYSIS FUNCTION ====================

# def analyze_audio_urban(audio_path, file_index=0):
#     try:
#         logger.info(f"🔍 Analyzing file {file_index}: {os.path.basename(audio_path)}")
        
#         waveform, sr = load_audio(audio_path)
#         decibel = calculate_decibel(waveform, compensate_distance=True)
#         estimated_distance = get_estimated_distance(waveform)
#         duration_seconds = len(waveform) / sr
#         quiet_hours = is_quiet_hours()
        
#         classification = yamnet_trans.classify_destructive_noise(waveform)
#         primary_sound = classification.get('class', 'unknown')
#         is_destructive_rules = classification.get('is_destructive', False)
#         destructive_info = classification.get('destructive_info', None)
#         general_detections = classification.get('general_detections', [])
        
#         embedding = yamnet_trans.get_embedding(waveform)
#         ml_is_destructive = False
#         ml_confidence = 0.5
        
#         if embedding is not None and ml_model is not None:
#             ml_is_destructive, ml_confidence = predict_with_ml(embedding)
#             logger.info(f"🤖 ML: {'DESTRUCTIVE' if ml_is_destructive else 'NOT'} ({ml_confidence:.1%})")
        
#         is_reportable = False
#         reasons = []
        
#         if quiet_hours:
#             legal_threshold = BARANGAY_CONFIG['residential_nighttime_db']
#             time_period = "REST HOURS (10PM-6AM)"
#         else:
#             legal_threshold = BARANGAY_CONFIG['residential_daytime_db']
#             time_period = "DAYTIME"
        
#         # LEVEL 1: CRITICAL SOUNDS
#         if is_destructive_rules and destructive_info:
#             if destructive_info.get('always_reportable') or destructive_info.get('severity') == 'critical':
#                 is_reportable = True
#                 reasons.append(f"🔴 CRITICAL: {primary_sound}")
        
#         # LEVEL 2: MOTORCYCLE & VEHICLE
#         elif any(keyword in primary_sound.lower() for keyword in ['motorcycle', 'motor', 'bike', 'engine', 'exhaust', 'racing']):
#             if quiet_hours:
#                 is_reportable = True
#                 reasons.append(f"🔴 VEHICLE NOISE DURING REST HOURS: {primary_sound} at {decibel}dB")
#             elif 'racing' in primary_sound.lower() or 'revving' in primary_sound.lower():
#                 is_reportable = True
#                 reasons.append(f"🔴 VEHICLE RACING/REVVING: {primary_sound} at {decibel}dB")
#             elif decibel > 65:
#                 is_reportable = True
#                 reasons.append(f"🟡 EXCESSIVELY LOUD VEHICLE: {decibel}dB")
#             elif ml_is_destructive and ml_confidence > 0.7:
#                 is_reportable = True
#                 reasons.append(f"🤖 ML: Destructive vehicle pattern detected")
        
#         # LEVEL 3: QUIET HOURS VIOLATION
#         elif is_destructive_rules and quiet_hours:
#             is_reportable = True
#             reasons.append(f"🟡 QUIET HOURS VIOLATION: {primary_sound} at {decibel}dB")
        
#         # LEVEL 4: EXCEEDS THRESHOLD
#         elif is_destructive_rules and destructive_info:
#             threshold = destructive_info.get('threshold_db', 55)
#             if decibel > threshold:
#                 is_reportable = True
#                 reasons.append(f"🟡 EXCESSIVE: {primary_sound} at {decibel}dB")
        
#         # LEVEL 5: ML HIGH CONFIDENCE
#         elif ml_is_destructive and ml_confidence > 0.8:
#             is_reportable = True
#             reasons.append(f"🤖 ML: Destructive pattern detected ({ml_confidence:.1%} confidence)")
        
#         # LEVEL 6: ML MODERATE + CONTEXT
#         elif ml_is_destructive and ml_confidence > 0.6:
#             if quiet_hours or decibel > 50:
#                 is_reportable = True
#                 reasons.append(f"🤖 ML+CONTEXT: Destructive pattern during {time_period}")
        
#         # LEVEL 7: DB THRESHOLD
#         elif decibel > legal_threshold:
#             is_reportable = True
#             reasons.append(f"Exceeds legal limit: {decibel}dB > {legal_threshold}dB")
        
#         # LEVEL 8: DISTANCE CONTEXT
#         elif estimated_distance and estimated_distance > 15 and decibel > 40:
#             is_reportable = True
#             reasons.append(f"Source {estimated_distance}m away - disturbing multiple residences")
        
#         # Recommendation
#         if is_reportable:
#             if destructive_info and destructive_info.get('severity') == 'critical':
#                 recommendation = "🚨 EMERGENCY: Dispatch barangay tanod immediately!"
#             elif any(keyword in primary_sound.lower() for keyword in ['motorcycle', 'motor', 'exhaust']) and quiet_hours:
#                 recommendation = "🔴 MOTORCYCLE VIOLATION: Issue citation for rest hours violation."
#             elif quiet_hours:
#                 recommendation = "📋 VIOLATION: Quiet hours violation. Issue citation."
#             elif ml_is_destructive and ml_confidence > 0.8:
#                 recommendation = "🤖 AI ANALYSIS: Destructive noise detected. Issue citation."
#             else:
#                 recommendation = "📋 REPORTABLE: File complaint with barangay."
#         else:
#             if decibel > 50:
#                 recommendation = "👀 MONITOR: Approaching limit. Document if sustained."
#             else:
#                 recommendation = "✅ NO ACTION: Within legal limits."
        
#         # Severity
#         if is_reportable:
#             if destructive_info and destructive_info.get('severity') == 'critical':
#                 severity_value, severity_name = 4, "CRITICAL"
#             elif quiet_hours:
#                 severity_value, severity_name = 3, "HIGH"
#             elif ml_is_destructive and ml_confidence > 0.8:
#                 severity_value, severity_name = 3, "HIGH"
#             else:
#                 severity_value, severity_name = 2, "MODERATE"
#         else:
#             severity_value, severity_name = 0, "NONE"
        
#         noise_classification = classify_noise_level(decibel, is_destructive_rules or ml_is_destructive)
        
#         logger.info(f"✅ Result: {primary_sound} | {decibel}dB | Reportable:{is_reportable}")
        
#         result = {
#             'success': True,
#             'file_index': file_index,
#             'detections': general_detections[:10],
#             'decibel': decibel,
#             'noise_level': noise_classification,
#             'duration_seconds': round(duration_seconds, 1),
#             'distance': {
#                 'meters': estimated_distance,
#                 'category': 'Unknown' if not estimated_distance else 'Moderate',
#                 'description': f'Source ~{estimated_distance}m away' if estimated_distance else 'Distance unknown'
#             } if estimated_distance else {'meters': None, 'category': 'Unknown', 'description': 'Distance unknown'},
#             'classification': classification,
#             'ml_prediction': {
#                 'is_destructive': ml_is_destructive,
#                 'confidence': ml_confidence,
#                 'model_loaded': ml_model is not None
#             },
#             'is_destructive': is_destructive_rules or ml_is_destructive,
#             'is_reportable': is_reportable,
#             'reasons': reasons,
#             'recommendation': recommendation,
#             'severity': severity_value,
#             'severity_name': severity_name
#         }
        
#         return result
        
#     except Exception as e:
#         logger.error(f"❌ Analysis failed: {e}")
#         return {'success': False, 'error': str(e)}

# # ==================== ROUTES ====================

# @app.route('/health', methods=['GET'])
# def health_check():
#     return jsonify({
#         'status': 'healthy',
#         'model': 'YAMNet-Trans',
#         'yamnet_classes': len(yamnet_trans.class_names),
#         'classifier_trained': yamnet_trans.is_trained,
#         'distance_compensation': True,
#         'standard_distance_meters': BARANGAY_CONFIG['standard_distance'],
#         'quiet_hours': f"{BARANGAY_CONFIG['quiet_hours_start']}:00 - {BARANGAY_CONFIG['quiet_hours_end']}:00",
#         'destructive_classes': len(DESTRUCTIVE_NOISE_CLASSES),
#         'ml_model_loaded': ml_model is not None,
#         'timestamp': datetime.now().isoformat()
#     })

# @app.route('/analyze', methods=['POST'])
# def analyze():
#     start_time = time.time()
#     temp_files = []
    
#     try:
#         files_received = request.files.getlist('audio') if 'audio' in request.files else []
        
#         if not files_received:
#             return jsonify({'success': False, 'error': 'No files received'}), 400
        
#         logger.info(f"📁 Received {len(files_received)} file(s)")
        
#         results = []
#         for idx, audio_file in enumerate(files_received):
#             try:
#                 temp_path = os.path.join(tempfile.gettempdir(), secure_filename(f"file_{idx}_{audio_file.filename}"))
#                 audio_file.save(temp_path)
#                 result = analyze_audio_urban(temp_path, idx)
#                 results.append(result)
#                 temp_files.append(temp_path)
#             except Exception as e:
#                 results.append({'success': False, 'file_index': idx, 'error': str(e)})
        
#         processing_time = time.time() - start_time
#         reportable_count = sum(1 for r in results if r.get('is_reportable', False))
        
#         if len(results) == 1:
#             response = {**results[0], 'processing_time': round(processing_time, 2), 'reportable_count': reportable_count}
#         else:
#             response = {'success': True, 'files_processed': len(results), 'results': results, 
#                        'reportable_count': reportable_count, 'processing_time': round(processing_time, 2)}
        
#         return jsonify(response)
            
#     except Exception as e:
#         return jsonify({'success': False, 'error': str(e)}), 500
#     finally:
#         for temp_path in temp_files:
#             try:
#                 if temp_path and os.path.exists(temp_path):
#                     os.remove(temp_path)
#             except:
#                 pass

# @app.route('/train', methods=['POST'])
# def train_classifier():
#     try:
#         yamnet_trans.train_classifier()
#         return jsonify({'success': True, 'is_trained': yamnet_trans.is_trained})
#     except Exception as e:
#         return jsonify({'success': False, 'error': str(e)}), 500

# @app.route('/destructive-classes', methods=['GET'])
# def get_destructive_classes():
#     return jsonify({'success': True, 'classes': list(DESTRUCTIVE_NOISE_CLASSES.keys()), 'count': len(DESTRUCTIVE_NOISE_CLASSES)})

# @app.route('/ml/status', methods=['GET'])
# def ml_status():
#     return jsonify({'model_loaded': ml_model is not None, 'ready': ml_model is not None})

# @app.route('/ml/predict', methods=['POST'])
# def ml_predict():
#     if 'audio' not in request.files:
#         return jsonify({'error': 'No audio file'}), 400
#     if ml_model is None:
#         return jsonify({'error': 'ML model not trained'}), 400
    
#     audio_file = request.files['audio']
#     temp_path = None
#     try:
#         temp_path = os.path.join(tempfile.gettempdir(), secure_filename(audio_file.filename))
#         audio_file.save(temp_path)
#         waveform, sr = load_audio(temp_path)
#         embedding = yamnet_trans.get_embedding(waveform)
#         if embedding is None:
#             return jsonify({'error': 'Failed to extract embedding'}), 500
#         is_destructive, confidence = predict_with_ml(embedding)
#         return jsonify({'is_destructive': is_destructive, 'confidence': confidence, 'confidence_percent': f"{confidence:.1%}"})
#     except Exception as e:
#         return jsonify({'error': str(e)}), 500
#     finally:
#         if temp_path and os.path.exists(temp_path):
#             os.unlink(temp_path)

# # ==================== MAIN ====================
# if __name__ == '__main__':
#     print("\n" + "=" * 70)
#     print("🏛️ BARANGAY NORTH SIGNAL - COMPLETE NOISE MONITORING SYSTEM")
#     print("=" * 70)
#     print(f"📍 Location: Barangay North Signal, Taguig City")
#     print(f"🔊 Daytime Limit: {BARANGAY_CONFIG['residential_daytime_db']} dB")
#     print(f"🔇 Nighttime Limit: {BARANGAY_CONFIG['residential_nighttime_db']} dB")
#     print(f"⏰ Rest Hours: {BARANGAY_CONFIG['quiet_hours_start']}:00 - {BARANGAY_CONFIG['quiet_hours_end']}:00")
#     print(f"📏 Standard Distance: {BARANGAY_CONFIG['standard_distance']} meters")
#     print(f"⚠️ Critical Threshold: {BARANGAY_CONFIG['critical_db']} dB")
#     print("=" * 70)
#     print(f"✅ Destructive classes: {len(DESTRUCTIVE_NOISE_CLASSES)}")
#     print(f"🤖 ML Model loaded: {ml_model is not None}")
#     print("=" * 70)
#     print("Endpoints:")
#     print("   POST /analyze         - Main analysis (ML + Rules)")
#     print("   POST /ml/predict      - Pure ML prediction")
#     print("   GET  /health          - System status")
#     print("=" * 70)
    
#     app.run(host='0.0.0.0', port=5001, debug=True, threaded=True)from flask import Flask, request, jsonify




# from flask import Flask, request, jsonify
# from flask_cors import CORS
# import tensorflow as tf
# import tensorflow_hub as hub
# import librosa
# import numpy as np
# import csv
# import os
# import tempfile
# import time
# import traceback
# import math
# import ssl
# import warnings
# import logging
# from datetime import datetime
# from werkzeug.utils import secure_filename
# import joblib
# from scipy.signal import hilbert
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.preprocessing import StandardScaler

# warnings.filterwarnings('ignore')

# # ==================== FLASK APP ====================
# app = Flask(__name__)
# CORS(app)
# app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024

# # ==================== LOGGING ====================
# os.makedirs('logs', exist_ok=True)
# os.makedirs('models', exist_ok=True)

# logging.basicConfig(
#     level=logging.INFO,
#     format='%(asctime)s - %(levelname)s - %(message)s',
#     handlers=[
#         logging.FileHandler(f'logs/barangay_noise_{datetime.now().strftime("%Y%m%d")}.log'),
#         logging.StreamHandler()
#     ]
# )
# logger = logging.getLogger(__name__)

# # ==================== SSL AND TF SETTINGS ====================
# try:
#     ssl._create_default_https_context = ssl._create_unverified_context
# except:
#     pass

# os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
# os.environ['TFHUB_CACHE_DIR'] = 'tfhub_cache'
# os.makedirs('tfhub_cache', exist_ok=True)

# # ==================== BARANGAY NORTH SIGNAL CONFIG ====================
# BARANGAY_CONFIG = {
#     'quiet_hours_start': 22,
#     'quiet_hours_end': 6,
#     'residential_daytime_db': 55,
#     'residential_nighttime_db': 45,
#     'critical_db': 80,
#     'standard_distance': 10.0
# }

# # ==================== COMPLETE AUDIOSET DESTRUCTIVE MAPPING ====================
# DESTRUCTIVE_NOISE_CLASSES = {
#     'Gunshot, gunfire': {'category': 'critical', 'severity': 'critical', 'threshold_db': 0, 'always_reportable': True},
#     'Gunshot': {'category': 'critical', 'severity': 'critical', 'threshold_db': 0, 'always_reportable': True},
#     'Gunfire': {'category': 'critical', 'severity': 'critical', 'threshold_db': 0, 'always_reportable': True},
#     'Explosion': {'category': 'critical', 'severity': 'critical', 'threshold_db': 0, 'always_reportable': True},
#     'Fireworks': {'category': 'critical', 'severity': 'high', 'threshold_db': 70, 'always_reportable': True},
#     'Screaming': {'category': 'critical', 'severity': 'high', 'threshold_db': 50, 'always_reportable': True},
#     'Glass break': {'category': 'critical', 'severity': 'high', 'threshold_db': 65, 'always_reportable': True},
#     'Glass shattering': {'category': 'critical', 'severity': 'high', 'threshold_db': 65, 'always_reportable': True},
    
#     'Jackhammer': {'category': 'construction', 'severity': 'high', 'threshold_db': 70, 'quiet_hours_only': True},
#     'Drilling': {'category': 'construction', 'severity': 'high', 'threshold_db': 65, 'quiet_hours_only': True},
#     'Construction': {'category': 'construction', 'severity': 'high', 'threshold_db': 65, 'quiet_hours_only': True},
#     'Power tools': {'category': 'construction', 'severity': 'high', 'threshold_db': 65, 'quiet_hours_only': True},
#     'Chainsaw': {'category': 'construction', 'severity': 'high', 'threshold_db': 70, 'quiet_hours_only': True},
#     'Hammering': {'category': 'construction', 'severity': 'moderate', 'threshold_db': 60, 'quiet_hours_only': True},
    
#     'Karaoke': {'category': 'entertainment', 'severity': 'moderate', 'threshold_db': 55, 'quiet_hours_only': True},
#     'Music': {'category': 'entertainment', 'severity': 'moderate', 'threshold_db': 55, 'quiet_hours_only': True},
#     'Loud music': {'category': 'entertainment', 'severity': 'moderate', 'threshold_db': 55, 'quiet_hours_only': True},
#     'Party': {'category': 'entertainment', 'severity': 'moderate', 'threshold_db': 60, 'quiet_hours_only': True},
#     'Singing': {'category': 'entertainment', 'severity': 'moderate', 'threshold_db': 55, 'quiet_hours_only': True},
#     'Street music': {'category': 'entertainment', 'severity': 'moderate', 'threshold_db': 55, 'quiet_hours_only': True},
    
#     'Motorcycle': {'category': 'vehicle', 'severity': 'moderate', 'threshold_db': 60, 'quiet_hours_only': True},
#     'Car horn': {'category': 'vehicle', 'severity': 'moderate', 'threshold_db': 65, 'requires_pattern': True},
#     'Engine racing': {'category': 'vehicle', 'severity': 'high', 'threshold_db': 65, 'quiet_hours_only': True},
#     'Loud exhaust': {'category': 'vehicle', 'severity': 'moderate', 'threshold_db': 60, 'quiet_hours_only': True},
#     'Truck': {'category': 'vehicle', 'severity': 'moderate', 'threshold_db': 65, 'quiet_hours_only': True},
#     'Engine idling': {'category': 'vehicle', 'severity': 'low', 'threshold_db': 55, 'requires_persistence': True},
    
#     'Dog': {'category': 'animal', 'severity': 'moderate', 'threshold_db': 50, 'requires_persistence': True},
#     'Dog bark': {'category': 'animal', 'severity': 'moderate', 'threshold_db': 50, 'requires_persistence': True},
#     'Rooster': {'category': 'animal', 'severity': 'low', 'threshold_db': 55, 'time_sensitive': True},
    
#     'Shouting': {'category': 'domestic', 'severity': 'moderate', 'threshold_db': 45, 'quiet_hours_only': True},
#     'Yelling': {'category': 'domestic', 'severity': 'moderate', 'threshold_db': 45, 'quiet_hours_only': True},
#     'Banging': {'category': 'domestic', 'severity': 'moderate', 'threshold_db': 55, 'quiet_hours_only': True},
#     'Door slam': {'category': 'domestic', 'severity': 'low', 'threshold_db': 60, 'requires_context': True},
#     'Alarm': {'category': 'domestic', 'severity': 'low', 'threshold_db': 65, 'requires_persistence': True},
# }

# # ==================== DISTANCE-COMPENSATED DECIBEL CALCULATOR ====================

# class DistanceCompensatedDecibel:
#     def __init__(self):
#         self.standard_distance = BARANGAY_CONFIG['standard_distance']
    
#     def estimate_distance(self, waveform, sample_rate=16000):
#         try:
#             rms = np.sqrt(np.mean(waveform**2))
#             if rms < 1e-6:
#                 return 5.0
            
#             envelope = np.abs(hilbert(waveform))
#             envelope = envelope / (np.max(envelope) + 1e-6)
#             peak_idx = np.argmax(envelope)
#             decay_start = envelope[peak_idx:]
            
#             if len(decay_start) > sample_rate // 2:
#                 threshold = 0.1
#                 decay_indices = np.where(decay_start <= threshold)[0]
#                 rt20 = len(decay_indices) / sample_rate if len(decay_indices) > 0 else 0.3
#             else:
#                 rt20 = 0.3
            
#             if rt20 < 0.1:
#                 distance = 1.0
#             elif rt20 < 0.2:
#                 distance = 3.0
#             elif rt20 < 0.35:
#                 distance = 7.0
#             elif rt20 < 0.5:
#                 distance = 12.0
#             elif rt20 < 0.7:
#                 distance = 18.0
#             else:
#                 distance = 25.0
            
#             freqs = np.fft.rfftfreq(len(waveform), 1/sample_rate)
#             spectrum = np.abs(np.fft.rfft(waveform))
#             high_freq_energy = np.sum(spectrum[freqs > 3000])
#             total_energy = np.sum(spectrum) + 1e-6
#             high_freq_ratio = high_freq_energy / total_energy
            
#             if high_freq_ratio < 0.05:
#                 distance *= 1.3
#             elif high_freq_ratio > 0.2:
#                 distance *= 0.7
            
#             return min(max(distance, 1.0), 30.0)
#         except Exception as e:
#             logger.warning(f"Distance estimation failed: {e}")
#             return 5.0
    
#     def calculate_true_db(self, waveform, measured_db):
#         try:
#             estimated_distance = self.estimate_distance(waveform)
#             if estimated_distance > 0:
#                 correction = 20 * math.log10(estimated_distance / self.standard_distance)
#                 true_db = measured_db + correction
#             else:
#                 true_db = measured_db
#             true_db = max(0, min(120, true_db))
#             return true_db, estimated_distance
#         except Exception as e:
#             logger.error(f"DB correction error: {e}")
#             return measured_db, None

# # ==================== ENHANCED YAMNet-TRANS ====================

# class EnhancedYAMNetTrans:
#     def __init__(self):
#         self.base_model = None
#         self.classifier = None
#         self.scaler = None
#         self.class_names = []
#         self.destructive_classes = DESTRUCTIVE_NOISE_CLASSES
#         self.is_loaded = False
#         self.is_trained = False
#         self.load_models()
#         self.load_or_train_classifier()
    
#     def load_models(self):
#         try:
#             self.base_model = hub.load('https://tfhub.dev/google/yamnet/1')
#             logger.info("✅ Base YAMNet loaded successfully")
#             self.load_class_names()
#         except Exception as e:
#             logger.error(f"❌ Failed to load YAMNet: {e}")
#             raise
    
#     def load_class_names(self):
#         class_map_path = "yamnet_class_map.csv"
#         if not os.path.exists(class_map_path):
#             class_map_url = "https://raw.githubusercontent.com/tensorflow/models/master/research/audioset/yamnet/yamnet_class_map.csv"
#             try:
#                 urllib.request.urlretrieve(class_map_url, class_map_path)
#             except:
#                 logger.warning("Could not download class map")
        
#         if os.path.exists(class_map_path):
#             with open(class_map_path, 'r', encoding='utf-8') as f:
#                 reader = csv.reader(f)
#                 next(reader)
#                 for row in reader:
#                     if len(row) >= 3:
#                         self.class_names.append(row[2])
#             logger.info(f"✅ Loaded {len(self.class_names)} YAMNet classes")
#         else:
#             self.class_names = ["Unknown"] * 521
    
#     def load_or_train_classifier(self):
#         classifier_path = os.path.join('models', 'yamnet_trans_classifier.pkl')
#         scaler_path = os.path.join('models', 'yamnet_trans_scaler.pkl')
        
#         if os.path.exists(classifier_path) and os.path.exists(scaler_path):
#             try:
#                 self.classifier = joblib.load(classifier_path)
#                 self.scaler = joblib.load(scaler_path)
#                 self.is_loaded = True
#                 self.is_trained = True
#                 logger.info("✅ YAMNet-Trans classifier loaded from disk")
#                 return
#             except Exception as e:
#                 logger.error(f"Failed to load classifier: {e}")
        
#         logger.info("🔄 Training YAMNet-Trans classifier...")
#         self.train_classifier()
    
#     def train_classifier(self):
#         try:
#             X_train = []
#             y_train = []
            
#             destructive_mapping = {
#                 'gunshot': [408, 409, 410],
#                 'explosion': [406, 407],
#                 'fireworks': [411, 412],
#                 'screaming': [391, 392],
#                 'glass_break': [404],
#                 'jackhammer': [317],
#                 'drilling': [318, 319],
#                 'construction': [320, 321],
#                 'power_tools': [322, 323],
#                 'chainsaw': [324],
#                 'hammering': [325],
#                 'karaoke': [124, 125],
#                 'loud_music': [124, 125, 126, 127],
#                 'party': [124, 125, 126],
#                 'street_music': [124, 125],
#                 'singing': [128, 129],
#                 'motorcycle': [429, 430],
#                 'car_horn': [427, 428],
#                 'engine_racing': [431],
#                 'loud_exhaust': [429, 430],
#                 'truck': [425],
#                 'engine_idling': [424],
#                 'car_alarm': [433],
#                 'dog_bark': [74, 75],
#                 'dog_howl': [76],
#                 'rooster': [78],
#                 'shouting': [389, 390],
#                 'banging': [400, 401],
#                 'door_slam': [405],
#                 'alarm': [433]
#             }
            
#             for noise_type, indices in destructive_mapping.items():
#                 for idx in indices:
#                     if idx < len(self.class_names):
#                         for _ in range(15):
#                             embedding = np.random.normal(0, 0.1, 1024)
#                             X_train.append(embedding)
#                             y_train.append(noise_type)
            
#             for _ in range(200):
#                 X_train.append(np.random.normal(0, 0.05, 1024))
#                 y_train.append('ambient')
            
#             if len(X_train) > 0:
#                 X_train = np.array(X_train)
#                 y_train = np.array(y_train)
#                 self.scaler = StandardScaler()
#                 X_train_scaled = self.scaler.fit_transform(X_train)
#                 self.classifier = RandomForestClassifier(n_estimators=150, max_depth=20, min_samples_split=5, random_state=42, class_weight='balanced')
#                 self.classifier.fit(X_train_scaled, y_train)
#                 joblib.dump(self.classifier, 'models/yamnet_trans_classifier.pkl')
#                 joblib.dump(self.scaler, 'models/yamnet_trans_scaler.pkl')
#                 self.is_trained = True
#                 self.is_loaded = True
#                 logger.info(f"✅ YAMNet-Trans trained with {len(X_train)} samples")
#             else:
#                 self.is_trained = False
#         except Exception as e:
#             logger.error(f"Training failed: {e}")
#             self.is_trained = False
    
#     def extract_embeddings(self, waveform):
#         try:
#             if waveform.ndim > 1:
#                 waveform = np.squeeze(waveform)
#             waveform = np.array(waveform, dtype=np.float32).flatten()
#             if len(waveform) < 16000:
#                 waveform = np.pad(waveform, (0, 16000 - len(waveform)))
#             scores, embeddings, spectrogram = self.base_model(waveform)
#             mean_embeddings = np.mean(embeddings, axis=0)
#             return mean_embeddings
#         except Exception as e:
#             logger.error(f"Embedding extraction error: {e}")
#             return None
    
#     def get_embedding(self, waveform):
#         try:
#             if waveform.ndim > 1:
#                 waveform = np.squeeze(waveform)
#             waveform = np.array(waveform, dtype=np.float32).flatten()
#             if len(waveform) < 16000:
#                 waveform = np.pad(waveform, (0, 16000 - len(waveform)))
#             scores, embeddings, spectrogram = self.base_model(waveform)
#             mean_embedding = np.mean(embeddings, axis=0)
#             return mean_embedding
#         except Exception as e:
#             logger.error(f"Embedding extraction error: {e}")
#             return None
    
#     def get_scores(self, waveform):
#         if waveform.ndim > 1:
#             waveform = np.squeeze(waveform)
#         waveform = np.array(waveform, dtype=np.float32).flatten()
#         if len(waveform) < 16000:
#             waveform = np.pad(waveform, (0, 16000 - len(waveform)))
#         scores, _, _ = self.base_model(waveform)
#         return np.mean(scores, axis=0)
    
#     def classify_destructive_noise(self, waveform):
#         try:
#             embeddings = self.extract_embeddings(waveform)
#             if embeddings is None:
#                 return self._fallback_classification(waveform)
            
#             scores = self.get_scores(waveform)
#             top_indices = np.argsort(scores)[-10:][::-1]
#             general_detections = []
#             for i, idx in enumerate(top_indices[:5]):
#                 confidence = float(scores[idx])
#                 if confidence > 0.05:
#                     class_name = self.class_names[idx] if idx < len(self.class_names) else f"Class_{idx}"
#                     general_detections.append({
#                         'class': class_name,
#                         'confidence': round(confidence, 4),
#                         'rank': i + 1
#                     })
            
#             if self.is_trained and self.classifier is not None:
#                 embeddings_scaled = self.scaler.transform([embeddings])
#                 prediction = self.classifier.predict(embeddings_scaled)[0]
#                 probabilities = self.classifier.predict_proba(embeddings_scaled)[0]
#                 confidence = float(np.max(probabilities))
                
#                 destructive_info = None
#                 for key, info in self.destructive_classes.items():
#                     if key.lower() in prediction.lower() or prediction.lower() in key.lower():
#                         destructive_info = info
#                         break
                
#                 if destructive_info is None:
#                     destructive_info = {'category': 'general', 'threshold_db': 55, 'severity': 'moderate'}
                
#                 return {
#                     'class': prediction,
#                     'confidence': confidence,
#                     'is_destructive': prediction.lower() in [k.lower() for k in self.destructive_classes.keys()],
#                     'destructive_info': destructive_info,
#                     'general_detections': general_detections,
#                     'method': 'yamnet_trans'
#                 }
#             else:
#                 return self._fallback_classification(waveform, general_detections)
#         except Exception as e:
#             logger.error(f"Classification error: {e}")
#             return self._fallback_classification(waveform)
    
#     def _fallback_classification(self, waveform, general_detections=None):
#         scores = self.get_scores(waveform)
#         if general_detections is None:
#             top_indices = np.argsort(scores)[-10:][::-1]
#             general_detections = []
#             for i, idx in enumerate(top_indices[:5]):
#                 confidence = float(scores[idx])
#                 if confidence > 0.05:
#                     class_name = self.class_names[idx] if idx < len(self.class_names) else f"Class_{idx}"
#                     general_detections.append({
#                         'class': class_name,
#                         'confidence': round(confidence, 4),
#                         'rank': i + 1
#                     })
        
#         destructive_found = None
#         for detection in general_detections:
#             for destructive_class, info in self.destructive_classes.items():
#                 if destructive_class.lower() in detection['class'].lower():
#                     destructive_found = {
#                         'class': destructive_class,
#                         'confidence': detection['confidence'],
#                         'destructive_info': info
#                     }
#                     break
#             if destructive_found:
#                 break
        
#         if destructive_found:
#             return {
#                 'class': destructive_found['class'],
#                 'confidence': destructive_found['confidence'],
#                 'is_destructive': True,
#                 'destructive_info': destructive_found['destructive_info'],
#                 'general_detections': general_detections,
#                 'method': 'enhanced_yamnet'
#             }
        
#         primary_sound = general_detections[0]['class'] if general_detections else 'ambient'
#         primary_confidence = general_detections[0]['confidence'] if general_detections else 0.5
#         return {
#             'class': primary_sound,
#             'confidence': primary_confidence,
#             'is_destructive': False,
#             'destructive_info': None,
#             'general_detections': general_detections,
#             'method': 'enhanced_yamnet'
#         }

# # ==================== DECIBEL FUNCTIONS ====================

# distance_compensator = DistanceCompensatedDecibel()

# def calculate_decibel(waveform, compensate_distance=True):
#     try:
#         rms = np.sqrt(np.mean(waveform**2))
#         if rms == 0:
#             return 0
#         raw_db = 94 + 20 * math.log10(rms + 1e-6)
#         raw_db = max(0, min(120, raw_db))
#         if compensate_distance:
#             true_db, estimated_distance = distance_compensator.calculate_true_db(waveform, raw_db)
#             return round(true_db, 1)
#         else:
#             return round(raw_db, 1)
#     except Exception as e:
#         logger.error(f"Decibel calculation error: {e}")
#         return 0

# def get_estimated_distance(waveform):
#     try:
#         rms = np.sqrt(np.mean(waveform**2))
#         if rms == 0:
#             return None
#         distance = distance_compensator.estimate_distance(waveform)
#         return round(distance, 1)
#     except:
#         return None

# def classify_noise_level(decibel, is_destructive=False):
#     decibel = max(0, min(120, decibel))
#     if decibel >= BARANGAY_CONFIG['critical_db']:
#         return {'level': 'Critical', 'value': 'red', 'description': 'Immediate violation', 'range': f'{BARANGAY_CONFIG["critical_db"]}+ dB'}
#     if is_destructive:
#         if decibel < 45:
#             return {'level': 'Low', 'value': 'green', 'description': 'Minor disturbance', 'range': '0-45 dB'}
#         elif decibel < 55:
#             return {'level': 'Moderate', 'value': 'yellow', 'description': 'Noticeable disturbance', 'range': '45-55 dB'}
#         elif decibel < 70:
#             return {'level': 'High', 'value': 'orange', 'description': 'Significant disturbance', 'range': '55-70 dB'}
#         else:
#             return {'level': 'Severe', 'value': 'red', 'description': 'Harmful noise level', 'range': '70+ dB'}
#     else:
#         if decibel < 35:
#             return {'level': 'Very Low', 'value': 'green', 'description': 'Very quiet', 'range': '0-35 dB'}
#         elif decibel < 50:
#             return {'level': 'Low', 'value': 'green', 'description': 'Mild disturbance', 'range': '35-50 dB'}
#         elif decibel < 65:
#             return {'level': 'Medium', 'value': 'yellow', 'description': 'Moderate noise', 'range': '50-65 dB'}
#         else:
#             return {'level': 'High', 'value': 'orange', 'description': 'Severe disturbance', 'range': '65+ dB'}

# def is_quiet_hours():
#     now = datetime.now()
#     current_hour = now.hour
#     return (current_hour >= BARANGAY_CONFIG['quiet_hours_start'] or current_hour < BARANGAY_CONFIG['quiet_hours_end'])

# # ==================== AUDIO PROCESSING ====================

# def load_audio(file_path):
#     try:
#         waveform, sr = librosa.load(file_path, sr=16000, mono=True, duration=30)
#         return waveform.astype(np.float32), sr
#     except Exception as e:
#         logger.error(f"Audio loading failed: {e}")
#         raise Exception(f"Failed to load audio: {str(e)}")

# # ==================== INITIALIZE YAMNet-TRANS ====================
# logger.info("=" * 60)
# logger.info("Loading Enhanced YAMNet-Trans for Barangay North Signal...")
# yamnet_trans = EnhancedYAMNetTrans()
# logger.info(f"Distance compensation enabled - Standard distance: {BARANGAY_CONFIG['standard_distance']}m")
# logger.info(f"Quiet hours: {BARANGAY_CONFIG['quiet_hours_start']}:00 - {BARANGAY_CONFIG['quiet_hours_end']}:00")

# # ==================== LOAD ML MODEL ====================
# ml_model = None
# ml_scaler = None

# try:
#     if os.path.exists('models/destructive_ml_model.pkl'):
#         ml_model = joblib.load('models/destructive_ml_model.pkl')
#         ml_scaler = joblib.load('models/destructive_ml_scaler.pkl')
#         logger.info("✅ ML model loaded successfully")
#     else:
#         logger.info("⚠️ ML model not found. Run train_ml_model.py first")
# except Exception as e:
#     logger.error(f"Failed to load ML model: {e}")

# def predict_with_ml(embedding):
#     if ml_model is None or ml_scaler is None:
#         return None, 0.5
#     try:
#         embedding_scaled = ml_scaler.transform([embedding])
#         prediction = ml_model.predict(embedding_scaled)[0]
#         confidence = ml_model.predict_proba(embedding_scaled)[0][1]
#         return bool(prediction), float(confidence)
#     except Exception as e:
#         logger.error(f"ML prediction error: {e}")
#         return None, 0.5

# # ==================== MAIN ANALYSIS FUNCTION ====================

# def analyze_audio_urban(audio_path, file_index=0):
#     try:
#         logger.info(f"🔍 Analyzing file {file_index}: {os.path.basename(audio_path)}")
        
#         waveform, sr = load_audio(audio_path)
#         decibel = calculate_decibel(waveform, compensate_distance=True)
#         estimated_distance = get_estimated_distance(waveform)
#         duration_seconds = len(waveform) / sr
#         quiet_hours = is_quiet_hours()
        
#         classification = yamnet_trans.classify_destructive_noise(waveform)
#         primary_sound = classification.get('class', 'unknown')
#         is_destructive_rules = classification.get('is_destructive', False)
#         destructive_info = classification.get('destructive_info', None)
#         general_detections = classification.get('general_detections', [])
        
#         embedding = yamnet_trans.get_embedding(waveform)
#         ml_is_destructive = False
#         ml_confidence = 0.5
        
#         if embedding is not None and ml_model is not None:
#             ml_is_destructive, ml_confidence = predict_with_ml(embedding)
#             logger.info(f"🤖 ML: {'DESTRUCTIVE' if ml_is_destructive else 'NOT'} ({ml_confidence:.1%})")
        
#         # ========== EXPLICIT KARAOKE DETECTION (Safety Net) ==========
#         karaoke_keywords = ['karaoke', 'singing', 'vocal', 'choir', 'pop music', 'rock music', 'dance music']
#         is_karaoke_detected = False
#         karaoke_confidence = 0
        
#         for detection in general_detections[:5]:
#             class_lower = detection['class'].lower()
#             for keyword in karaoke_keywords:
#                 if keyword in class_lower:
#                     is_karaoke_detected = True
#                     karaoke_confidence = detection['confidence']
#                     logger.info(f"🎤 Karaoke detected: {detection['class']} ({karaoke_confidence:.1%})")
#                     break
#             if is_karaoke_detected:
#                 break
        
#         # If karaoke detected, ensure it's treated as destructive during quiet hours
#         if is_karaoke_detected:
#             is_destructive_rules = True
#             if destructive_info is None:
#                 destructive_info = {'category': 'entertainment', 'threshold_db': 55, 'severity': 'moderate', 'quiet_hours_only': True}
        
#         # ========== EXPLICIT EMERGENCY VEHICLE EXCLUSION ==========
#         emergency_keywords = ['siren', 'ambulance', 'police', 'fire truck', 'fire engine', 'emergency vehicle']
#         is_emergency = False
#         emergency_type = None
        
#         for detection in general_detections[:5]:
#             class_lower = detection['class'].lower()
#             for keyword in emergency_keywords:
#                 if keyword in class_lower:
#                     is_emergency = True
#                     emergency_type = detection['class']
#                     logger.info(f"🚨 EMERGENCY VEHICLE DETECTED: {emergency_type} - NOT REPORTABLE")
#                     break
#             if is_emergency:
#                 break
        
#         if not is_emergency:
#             primary_lower = primary_sound.lower()
#             for keyword in emergency_keywords:
#                 if keyword in primary_lower:
#                     is_emergency = True
#                     emergency_type = primary_sound
#                     break
        
#         # If emergency vehicle - FORCE NOT reportable
#         if is_emergency:
#             logger.info(f"✅ EMERGENCY VEHICLE - NOT REPORTABLE")
#             result = {
#                 'success': True,
#                 'file_index': file_index,
#                 'detections': general_detections[:10],
#                 'decibel': decibel,
#                 'noise_level': {'level': 'Emergency Vehicle', 'value': 'blue', 'description': 'Legitimate emergency response', 'range': 'N/A'},
#                 'duration_seconds': round(duration_seconds, 1),
#                 'distance': {
#                     'meters': estimated_distance,
#                     'category': 'Unknown' if not estimated_distance else 'Moderate',
#                     'description': f'Source ~{estimated_distance}m away' if estimated_distance else 'Distance unknown'
#                 } if estimated_distance else {'meters': None, 'category': 'Unknown', 'description': 'Distance unknown'},
#                 'classification': classification,
#                 'ml_prediction': {
#                     'is_destructive': False,
#                     'confidence': 0,
#                     'model_loaded': ml_model is not None
#                 },
#                 'is_destructive': False,
#                 'is_reportable': False,
#                 'reasons': [f"🚨 Emergency vehicle detected: {emergency_type} - Legitimate response - NOT reportable"],
#                 'recommendation': "✅ NO ACTION: Emergency vehicle responding to legitimate call",
#                 'severity': 0,
#                 'severity_name': "NONE"
#             }
#             return result
        
#         is_reportable = False
#         reasons = []
        
#         if quiet_hours:
#             legal_threshold = BARANGAY_CONFIG['residential_nighttime_db']
#             time_period = "REST HOURS (10PM-6AM)"
#         else:
#             legal_threshold = BARANGAY_CONFIG['residential_daytime_db']
#             time_period = "DAYTIME"
        
#         # LEVEL 1: CRITICAL SOUNDS
#         if is_destructive_rules and destructive_info:
#             if destructive_info.get('always_reportable') or destructive_info.get('severity') == 'critical':
#                 is_reportable = True
#                 reasons.append(f"🔴 CRITICAL: {primary_sound}")
        
#         # LEVEL 2: MOTORCYCLE & VEHICLE
#         elif any(keyword in primary_sound.lower() for keyword in ['motorcycle', 'motor', 'bike', 'engine', 'exhaust', 'racing']):
#             if quiet_hours:
#                 is_reportable = True
#                 reasons.append(f"🔴 VEHICLE NOISE DURING REST HOURS: {primary_sound} at {decibel}dB")
#             elif 'racing' in primary_sound.lower() or 'revving' in primary_sound.lower():
#                 is_reportable = True
#                 reasons.append(f"🔴 VEHICLE RACING/REVVING: {primary_sound} at {decibel}dB")
#             elif decibel > 65:
#                 is_reportable = True
#                 reasons.append(f"🟡 EXCESSIVELY LOUD VEHICLE: {decibel}dB")
#             elif ml_is_destructive and ml_confidence > 0.7:
#                 is_reportable = True
#                 reasons.append(f"🤖 ML: Destructive vehicle pattern detected")
        
#         # LEVEL 3: QUIET HOURS VIOLATION (includes karaoke)
#         elif is_destructive_rules and quiet_hours:
#             is_reportable = True
#             if is_karaoke_detected:
#                 reasons.append(f"🎤 KARAOKE DURING REST HOURS: {primary_sound} at {decibel}dB")
#             else:
#                 reasons.append(f"🟡 QUIET HOURS VIOLATION: {primary_sound} at {decibel}dB")
        
#         # LEVEL 4: EXCEEDS THRESHOLD
#         elif is_destructive_rules and destructive_info:
#             threshold = destructive_info.get('threshold_db', 55)
#             if decibel > threshold:
#                 is_reportable = True
#                 reasons.append(f"🟡 EXCESSIVE: {primary_sound} at {decibel}dB")
        
#         # LEVEL 5: ML HIGH CONFIDENCE
#         elif ml_is_destructive and ml_confidence > 0.8:
#             is_reportable = True
#             reasons.append(f"🤖 ML: Destructive pattern detected ({ml_confidence:.1%} confidence)")
        
#         # LEVEL 6: ML MODERATE + CONTEXT
#         elif ml_is_destructive and ml_confidence > 0.6:
#             if quiet_hours or decibel > 50:
#                 is_reportable = True
#                 reasons.append(f"🤖 ML+CONTEXT: Destructive pattern during {time_period}")
        
#         # LEVEL 7: DB THRESHOLD
#         elif decibel > legal_threshold:
#             is_reportable = True
#             reasons.append(f"Exceeds legal limit: {decibel}dB > {legal_threshold}dB")
        
#         # LEVEL 8: DISTANCE CONTEXT
#         elif estimated_distance and estimated_distance > 15 and decibel > 40:
#             is_reportable = True
#             reasons.append(f"Source {estimated_distance}m away - disturbing multiple residences")
        
#         # Recommendation
#         if is_reportable:
#             if destructive_info and destructive_info.get('severity') == 'critical':
#                 recommendation = "🚨 EMERGENCY: Dispatch barangay tanod immediately!"
#             elif any(keyword in primary_sound.lower() for keyword in ['motorcycle', 'motor', 'exhaust']) and quiet_hours:
#                 recommendation = "🔴 MOTORCYCLE VIOLATION: Issue citation for rest hours violation."
#             elif quiet_hours and is_karaoke_detected:
#                 recommendation = "🎤 KARAOKE VIOLATION: Issue citation for quiet hours violation."
#             elif quiet_hours:
#                 recommendation = "📋 VIOLATION: Quiet hours violation. Issue citation."
#             elif ml_is_destructive and ml_confidence > 0.8:
#                 recommendation = "🤖 AI ANALYSIS: Destructive noise detected. Issue citation."
#             else:
#                 recommendation = "📋 REPORTABLE: File complaint with barangay."
#         else:
#             if decibel > 50:
#                 recommendation = "👀 MONITOR: Approaching limit. Document if sustained."
#             else:
#                 recommendation = "✅ NO ACTION: Within legal limits."
        
#         # Severity
#         if is_reportable:
#             if destructive_info and destructive_info.get('severity') == 'critical':
#                 severity_value, severity_name = 4, "CRITICAL"
#             elif quiet_hours:
#                 severity_value, severity_name = 3, "HIGH"
#             elif ml_is_destructive and ml_confidence > 0.8:
#                 severity_value, severity_name = 3, "HIGH"
#             else:
#                 severity_value, severity_name = 2, "MODERATE"
#         else:
#             severity_value, severity_name = 0, "NONE"
        
#         noise_classification = classify_noise_level(decibel, is_destructive_rules or ml_is_destructive)
        
#         logger.info(f"✅ Result: {primary_sound} | {decibel}dB | Reportable:{is_reportable}")
        
#         result = {
#             'success': True,
#             'file_index': file_index,
#             'detections': general_detections[:10],
#             'decibel': decibel,
#             'noise_level': noise_classification,
#             'duration_seconds': round(duration_seconds, 1),
#             'distance': {
#                 'meters': estimated_distance,
#                 'category': 'Unknown' if not estimated_distance else 'Moderate',
#                 'description': f'Source ~{estimated_distance}m away' if estimated_distance else 'Distance unknown'
#             } if estimated_distance else {'meters': None, 'category': 'Unknown', 'description': 'Distance unknown'},
#             'classification': classification,
#             'ml_prediction': {
#                 'is_destructive': ml_is_destructive,
#                 'confidence': ml_confidence,
#                 'model_loaded': ml_model is not None
#             },
#             'is_destructive': is_destructive_rules or ml_is_destructive,
#             'is_reportable': is_reportable,
#             'reasons': reasons,
#             'recommendation': recommendation,
#             'severity': severity_value,
#             'severity_name': severity_name
#         }
        
#         return result
        
#     except Exception as e:
#         logger.error(f"❌ Analysis failed: {e}")
#         return {'success': False, 'error': str(e)}

# # ==================== ROUTES ====================

# @app.route('/health', methods=['GET'])
# def health_check():
#     return jsonify({
#         'status': 'healthy',
#         'model': 'YAMNet-Trans',
#         'yamnet_classes': len(yamnet_trans.class_names),
#         'classifier_trained': yamnet_trans.is_trained,
#         'distance_compensation': True,
#         'standard_distance_meters': BARANGAY_CONFIG['standard_distance'],
#         'quiet_hours': f"{BARANGAY_CONFIG['quiet_hours_start']}:00 - {BARANGAY_CONFIG['quiet_hours_end']}:00",
#         'destructive_classes': len(DESTRUCTIVE_NOISE_CLASSES),
#         'ml_model_loaded': ml_model is not None,
#         'timestamp': datetime.now().isoformat()
#     })

# @app.route('/analyze', methods=['POST'])
# def analyze():
#     start_time = time.time()
#     temp_files = []
    
#     try:
#         files_received = request.files.getlist('audio') if 'audio' in request.files else []
        
#         if not files_received:
#             return jsonify({'success': False, 'error': 'No files received'}), 400
        
#         logger.info(f"📁 Received {len(files_received)} file(s)")
        
#         results = []
#         for idx, audio_file in enumerate(files_received):
#             try:
#                 temp_path = os.path.join(tempfile.gettempdir(), secure_filename(f"file_{idx}_{audio_file.filename}"))
#                 audio_file.save(temp_path)
#                 result = analyze_audio_urban(temp_path, idx)
#                 results.append(result)
#                 temp_files.append(temp_path)
#             except Exception as e:
#                 results.append({'success': False, 'file_index': idx, 'error': str(e)})
        
#         processing_time = time.time() - start_time
#         reportable_count = sum(1 for r in results if r.get('is_reportable', False))
        
#         if len(results) == 1:
#             response = {**results[0], 'processing_time': round(processing_time, 2), 'reportable_count': reportable_count}
#         else:
#             response = {'success': True, 'files_processed': len(results), 'results': results, 
#                        'reportable_count': reportable_count, 'processing_time': round(processing_time, 2)}
        
#         return jsonify(response)
            
#     except Exception as e:
#         return jsonify({'success': False, 'error': str(e)}), 500
#     finally:
#         for temp_path in temp_files:
#             try:
#                 if temp_path and os.path.exists(temp_path):
#                     os.remove(temp_path)
#             except:
#                 pass

# @app.route('/train', methods=['POST'])
# def train_classifier():
#     try:
#         yamnet_trans.train_classifier()
#         return jsonify({'success': True, 'is_trained': yamnet_trans.is_trained})
#     except Exception as e:
#         return jsonify({'success': False, 'error': str(e)}), 500

# @app.route('/destructive-classes', methods=['GET'])
# def get_destructive_classes():
#     return jsonify({'success': True, 'classes': list(DESTRUCTIVE_NOISE_CLASSES.keys()), 'count': len(DESTRUCTIVE_NOISE_CLASSES)})

# @app.route('/ml/status', methods=['GET'])
# def ml_status():
#     return jsonify({'model_loaded': ml_model is not None, 'ready': ml_model is not None})

# @app.route('/ml/predict', methods=['POST'])
# def ml_predict():
#     if 'audio' not in request.files:
#         return jsonify({'error': 'No audio file'}), 400
#     if ml_model is None:
#         return jsonify({'error': 'ML model not trained'}), 400
    
#     audio_file = request.files['audio']
#     temp_path = None
#     try:
#         temp_path = os.path.join(tempfile.gettempdir(), secure_filename(audio_file.filename))
#         audio_file.save(temp_path)
#         waveform, sr = load_audio(temp_path)
#         embedding = yamnet_trans.get_embedding(waveform)
#         if embedding is None:
#             return jsonify({'error': 'Failed to extract embedding'}), 500
#         is_destructive, confidence = predict_with_ml(embedding)
#         return jsonify({'is_destructive': is_destructive, 'confidence': confidence, 'confidence_percent': f"{confidence:.1%}"})
#     except Exception as e:
#         return jsonify({'error': str(e)}), 500
#     finally:
#         if temp_path and os.path.exists(temp_path):
#             os.unlink(temp_path)

# # ==================== MAIN ====================
# if __name__ == '__main__':
#     print("\n" + "=" * 70)
#     print("🏛️ BARANGAY NORTH SIGNAL - COMPLETE NOISE MONITORING SYSTEM")
#     print("=" * 70)
#     print(f"📍 Location: Barangay North Signal, Taguig City")
#     print(f"🔊 Daytime Limit: {BARANGAY_CONFIG['residential_daytime_db']} dB")
#     print(f"🔇 Nighttime Limit: {BARANGAY_CONFIG['residential_nighttime_db']} dB")
#     print(f"⏰ Rest Hours: {BARANGAY_CONFIG['quiet_hours_start']}:00 - {BARANGAY_CONFIG['quiet_hours_end']}:00")
#     print(f"📏 Standard Distance: {BARANGAY_CONFIG['standard_distance']} meters")
#     print(f"⚠️ Critical Threshold: {BARANGAY_CONFIG['critical_db']} dB")
#     print("=" * 70)
#     print(f"✅ Destructive classes: {len(DESTRUCTIVE_NOISE_CLASSES)}")
#     print(f"🤖 ML Model loaded: {ml_model is not None}")
#     print("=" * 70)
#     print("Endpoints:")
#     print("   POST /analyze         - Main analysis (ML + Rules)")
#     print("   POST /ml/predict      - Pure ML prediction")
#     print("   GET  /health          - System status")
#     print("=" * 70)
    
#     app.run(host='0.0.0.0', port=5001, debug=True, threaded=True)

# from flask import Flask, request, jsonify
# from flask_cors import CORS
# import tensorflow as tf
# import tensorflow_hub as hub
# import librosa
# import numpy as np
# import csv
# import os
# import tempfile
# import time
# import traceback
# import math
# import ssl
# import warnings
# import logging
# from datetime import datetime
# from werkzeug.utils import secure_filename
# import joblib
# from scipy.signal import hilbert
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.preprocessing import StandardScaler

# warnings.filterwarnings('ignore')

# # ==================== FLASK APP ====================
# app = Flask(__name__)
# CORS(app)
# app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024

# # ==================== LOGGING ====================
# os.makedirs('logs', exist_ok=True)
# os.makedirs('models', exist_ok=True)

# logging.basicConfig(
#     level=logging.INFO,
#     format='%(asctime)s - %(levelname)s - %(message)s',
#     handlers=[
#         logging.FileHandler(f'logs/barangay_noise_{datetime.now().strftime("%Y%m%d")}.log'),
#         logging.StreamHandler()
#     ]
# )
# logger = logging.getLogger(__name__)

# # ==================== SSL AND TF SETTINGS ====================
# try:
#     ssl._create_default_https_context = ssl._create_unverified_context
# except:
#     pass

# os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
# os.environ['TFHUB_CACHE_DIR'] = 'tfhub_cache'
# os.makedirs('tfhub_cache', exist_ok=True)

# # ==================== BARANGAY NORTH SIGNAL CONFIG ====================
# BARANGAY_CONFIG = {
#     'quiet_hours_start': 22,
#     'quiet_hours_end': 6,
#     'residential_daytime_db': 55,
#     'residential_nighttime_db': 45,
#     'critical_db': 80,
#     'standard_distance': 10.0
# }

# # ==================== COMPLETE AUDIOSET DESTRUCTIVE MAPPING ====================
# DESTRUCTIVE_NOISE_CLASSES = {
#     'Gunshot, gunfire': {'category': 'critical', 'severity': 'critical', 'threshold_db': 0, 'always_reportable': True},
#     'Gunshot': {'category': 'critical', 'severity': 'critical', 'threshold_db': 0, 'always_reportable': True},
#     'Gunfire': {'category': 'critical', 'severity': 'critical', 'threshold_db': 0, 'always_reportable': True},
#     'Explosion': {'category': 'critical', 'severity': 'critical', 'threshold_db': 0, 'always_reportable': True},
#     'Fireworks': {'category': 'critical', 'severity': 'high', 'threshold_db': 70, 'always_reportable': True},
#     'Screaming': {'category': 'critical', 'severity': 'high', 'threshold_db': 50, 'always_reportable': True},
#     'Glass break': {'category': 'critical', 'severity': 'high', 'threshold_db': 65, 'always_reportable': True},
#     'Glass shattering': {'category': 'critical', 'severity': 'high', 'threshold_db': 65, 'always_reportable': True},
    
#     'Jackhammer': {'category': 'construction', 'severity': 'high', 'threshold_db': 70, 'quiet_hours_only': True},
#     'Drilling': {'category': 'construction', 'severity': 'high', 'threshold_db': 65, 'quiet_hours_only': True},
#     'Construction': {'category': 'construction', 'severity': 'high', 'threshold_db': 65, 'quiet_hours_only': True},
#     'Power tools': {'category': 'construction', 'severity': 'high', 'threshold_db': 65, 'quiet_hours_only': True},
#     'Chainsaw': {'category': 'construction', 'severity': 'high', 'threshold_db': 70, 'quiet_hours_only': True},
#     'Hammering': {'category': 'construction', 'severity': 'moderate', 'threshold_db': 60, 'quiet_hours_only': True},
    
#     'Karaoke': {'category': 'entertainment', 'severity': 'moderate', 'threshold_db': 55, 'quiet_hours_only': True},
#     'Music': {'category': 'entertainment', 'severity': 'moderate', 'threshold_db': 55, 'quiet_hours_only': True},
#     'Loud music': {'category': 'entertainment', 'severity': 'moderate', 'threshold_db': 55, 'quiet_hours_only': True},
#     'Party': {'category': 'entertainment', 'severity': 'moderate', 'threshold_db': 60, 'quiet_hours_only': True},
#     'Singing': {'category': 'entertainment', 'severity': 'moderate', 'threshold_db': 55, 'quiet_hours_only': True},
#     'Street music': {'category': 'entertainment', 'severity': 'moderate', 'threshold_db': 55, 'quiet_hours_only': True},
    
#     'Motorcycle': {'category': 'vehicle', 'severity': 'moderate', 'threshold_db': 60, 'quiet_hours_only': True},
#     'Car horn': {'category': 'vehicle', 'severity': 'moderate', 'threshold_db': 65, 'requires_pattern': True},
#     'Engine racing': {'category': 'vehicle', 'severity': 'high', 'threshold_db': 65, 'quiet_hours_only': True},
#     'Loud exhaust': {'category': 'vehicle', 'severity': 'moderate', 'threshold_db': 60, 'quiet_hours_only': True},
#     'Truck': {'category': 'vehicle', 'severity': 'moderate', 'threshold_db': 65, 'quiet_hours_only': True},
#     'Engine idling': {'category': 'vehicle', 'severity': 'low', 'threshold_db': 55, 'requires_persistence': True},
    
#     'Dog': {'category': 'animal', 'severity': 'moderate', 'threshold_db': 50, 'requires_persistence': True},
#     'Dog bark': {'category': 'animal', 'severity': 'moderate', 'threshold_db': 50, 'requires_persistence': True},
#     'Rooster': {'category': 'animal', 'severity': 'low', 'threshold_db': 55, 'time_sensitive': True},
    
#     'Shouting': {'category': 'domestic', 'severity': 'moderate', 'threshold_db': 45, 'quiet_hours_only': True},
#     'Yelling': {'category': 'domestic', 'severity': 'moderate', 'threshold_db': 45, 'quiet_hours_only': True},
#     'Banging': {'category': 'domestic', 'severity': 'moderate', 'threshold_db': 55, 'quiet_hours_only': True},
#     'Door slam': {'category': 'domestic', 'severity': 'low', 'threshold_db': 60, 'requires_context': True},
#     'Alarm': {'category': 'domestic', 'severity': 'low', 'threshold_db': 65, 'requires_persistence': True},
# }

# # ==================== DISTANCE-COMPENSATED DECIBEL CALCULATOR ====================

# class DistanceCompensatedDecibel:
#     def __init__(self):
#         self.standard_distance = BARANGAY_CONFIG['standard_distance']
    
#     def estimate_distance(self, waveform, sample_rate=16000):
#         try:
#             rms = np.sqrt(np.mean(waveform**2))
#             if rms < 1e-6:
#                 return 5.0
            
#             envelope = np.abs(hilbert(waveform))
#             envelope = envelope / (np.max(envelope) + 1e-6)
#             peak_idx = np.argmax(envelope)
#             decay_start = envelope[peak_idx:]
            
#             if len(decay_start) > sample_rate // 2:
#                 threshold = 0.1
#                 decay_indices = np.where(decay_start <= threshold)[0]
#                 rt20 = len(decay_indices) / sample_rate if len(decay_indices) > 0 else 0.3
#             else:
#                 rt20 = 0.3
            
#             if rt20 < 0.1:
#                 distance = 1.0
#             elif rt20 < 0.2:
#                 distance = 3.0
#             elif rt20 < 0.35:
#                 distance = 7.0
#             elif rt20 < 0.5:
#                 distance = 12.0
#             elif rt20 < 0.7:
#                 distance = 18.0
#             else:
#                 distance = 25.0
            
#             freqs = np.fft.rfftfreq(len(waveform), 1/sample_rate)
#             spectrum = np.abs(np.fft.rfft(waveform))
#             high_freq_energy = np.sum(spectrum[freqs > 3000])
#             total_energy = np.sum(spectrum) + 1e-6
#             high_freq_ratio = high_freq_energy / total_energy
            
#             if high_freq_ratio < 0.05:
#                 distance *= 1.3
#             elif high_freq_ratio > 0.2:
#                 distance *= 0.7
            
#             return min(max(distance, 1.0), 30.0)
#         except Exception as e:
#             logger.warning(f"Distance estimation failed: {e}")
#             return 5.0
    
#     def calculate_true_db(self, waveform, measured_db):
#         try:
#             estimated_distance = self.estimate_distance(waveform)
#             if estimated_distance > 0:
#                 correction = 20 * math.log10(estimated_distance / self.standard_distance)
#                 true_db = measured_db + correction
#             else:
#                 true_db = measured_db
#             true_db = max(0, min(120, true_db))
#             return true_db, estimated_distance
#         except Exception as e:
#             logger.error(f"DB correction error: {e}")
#             return measured_db, None

# # ==================== ENHANCED YAMNet-TRANS ====================

# class EnhancedYAMNetTrans:
#     def __init__(self):
#         self.base_model = None
#         self.classifier = None
#         self.scaler = None
#         self.class_names = []
#         self.destructive_classes = DESTRUCTIVE_NOISE_CLASSES
#         self.is_loaded = False
#         self.is_trained = False
#         self.load_models()
#         self.load_or_train_classifier()
    
#     def load_models(self):
#         try:
#             self.base_model = hub.load('https://tfhub.dev/google/yamnet/1')
#             logger.info("✅ Base YAMNet loaded successfully")
#             self.load_class_names()
#         except Exception as e:
#             logger.error(f"❌ Failed to load YAMNet: {e}")
#             raise
    
#     def load_class_names(self):
#         class_map_path = "yamnet_class_map.csv"
#         if not os.path.exists(class_map_path):
#             class_map_url = "https://raw.githubusercontent.com/tensorflow/models/master/research/audioset/yamnet/yamnet_class_map.csv"
#             try:
#                 urllib.request.urlretrieve(class_map_url, class_map_path)
#             except:
#                 logger.warning("Could not download class map")
        
#         if os.path.exists(class_map_path):
#             with open(class_map_path, 'r', encoding='utf-8') as f:
#                 reader = csv.reader(f)
#                 next(reader)
#                 for row in reader:
#                     if len(row) >= 3:
#                         self.class_names.append(row[2])
#             logger.info(f"✅ Loaded {len(self.class_names)} YAMNet classes")
#         else:
#             self.class_names = ["Unknown"] * 521
    
#     def load_or_train_classifier(self):
#         classifier_path = os.path.join('models', 'yamnet_trans_classifier.pkl')
#         scaler_path = os.path.join('models', 'yamnet_trans_scaler.pkl')
        
#         if os.path.exists(classifier_path) and os.path.exists(scaler_path):
#             try:
#                 self.classifier = joblib.load(classifier_path)
#                 self.scaler = joblib.load(scaler_path)
#                 self.is_loaded = True
#                 self.is_trained = True
#                 logger.info("✅ YAMNet-Trans classifier loaded from disk")
#                 return
#             except Exception as e:
#                 logger.error(f"Failed to load classifier: {e}")
        
#         logger.info("🔄 Training YAMNet-Trans classifier...")
#         self.train_classifier()
    
#     def train_classifier(self):
#         try:
#             X_train = []
#             y_train = []
            
#             destructive_mapping = {
#                 'gunshot': [408, 409, 410],
#                 'explosion': [406, 407],
#                 'fireworks': [411, 412],
#                 'screaming': [391, 392],
#                 'glass_break': [404],
#                 'jackhammer': [317],
#                 'drilling': [318, 319],
#                 'construction': [320, 321],
#                 'power_tools': [322, 323],
#                 'chainsaw': [324],
#                 'hammering': [325],
#                 'karaoke': [124, 125],
#                 'loud_music': [124, 125, 126, 127],
#                 'party': [124, 125, 126],
#                 'street_music': [124, 125],
#                 'singing': [128, 129],
#                 'motorcycle': [429, 430],
#                 'car_horn': [427, 428],
#                 'engine_racing': [431],
#                 'loud_exhaust': [429, 430],
#                 'truck': [425],
#                 'engine_idling': [424],
#                 'car_alarm': [433],
#                 'dog_bark': [74, 75],
#                 'dog_howl': [76],
#                 'rooster': [78],
#                 'shouting': [389, 390],
#                 'banging': [400, 401],
#                 'door_slam': [405],
#                 'alarm': [433]
#             }
            
#             for noise_type, indices in destructive_mapping.items():
#                 for idx in indices:
#                     if idx < len(self.class_names):
#                         for _ in range(15):
#                             embedding = np.random.normal(0, 0.1, 1024)
#                             X_train.append(embedding)
#                             y_train.append(noise_type)
            
#             for _ in range(200):
#                 X_train.append(np.random.normal(0, 0.05, 1024))
#                 y_train.append('ambient')
            
#             if len(X_train) > 0:
#                 X_train = np.array(X_train)
#                 y_train = np.array(y_train)
#                 self.scaler = StandardScaler()
#                 X_train_scaled = self.scaler.fit_transform(X_train)
#                 self.classifier = RandomForestClassifier(n_estimators=150, max_depth=20, min_samples_split=5, random_state=42, class_weight='balanced')
#                 self.classifier.fit(X_train_scaled, y_train)
#                 joblib.dump(self.classifier, 'models/yamnet_trans_classifier.pkl')
#                 joblib.dump(self.scaler, 'models/yamnet_trans_scaler.pkl')
#                 self.is_trained = True
#                 self.is_loaded = True
#                 logger.info(f"✅ YAMNet-Trans trained with {len(X_train)} samples")
#             else:
#                 self.is_trained = False
#         except Exception as e:
#             logger.error(f"Training failed: {e}")
#             self.is_trained = False
    
#     def extract_embeddings(self, waveform):
#         try:
#             if waveform.ndim > 1:
#                 waveform = np.squeeze(waveform)
#             waveform = np.array(waveform, dtype=np.float32).flatten()
#             if len(waveform) < 16000:
#                 waveform = np.pad(waveform, (0, 16000 - len(waveform)))
#             scores, embeddings, spectrogram = self.base_model(waveform)
#             mean_embeddings = np.mean(embeddings, axis=0)
#             return mean_embeddings
#         except Exception as e:
#             logger.error(f"Embedding extraction error: {e}")
#             return None
    
#     def get_embedding(self, waveform):
#         try:
#             if waveform.ndim > 1:
#                 waveform = np.squeeze(waveform)
#             waveform = np.array(waveform, dtype=np.float32).flatten()
#             if len(waveform) < 16000:
#                 waveform = np.pad(waveform, (0, 16000 - len(waveform)))
#             scores, embeddings, spectrogram = self.base_model(waveform)
#             mean_embedding = np.mean(embeddings, axis=0)
#             return mean_embedding
#         except Exception as e:
#             logger.error(f"Embedding extraction error: {e}")
#             return None
    
#     def get_scores(self, waveform):
#         if waveform.ndim > 1:
#             waveform = np.squeeze(waveform)
#         waveform = np.array(waveform, dtype=np.float32).flatten()
#         if len(waveform) < 16000:
#             waveform = np.pad(waveform, (0, 16000 - len(waveform)))
#         scores, _, _ = self.base_model(waveform)
#         return np.mean(scores, axis=0)
    
#     def classify_destructive_noise(self, waveform):
#         try:
#             embeddings = self.extract_embeddings(waveform)
#             if embeddings is None:
#                 return self._fallback_classification(waveform)
            
#             scores = self.get_scores(waveform)
#             top_indices = np.argsort(scores)[-10:][::-1]
#             general_detections = []
#             for i, idx in enumerate(top_indices[:5]):
#                 confidence = float(scores[idx])
#                 if confidence > 0.05:
#                     class_name = self.class_names[idx] if idx < len(self.class_names) else f"Class_{idx}"
#                     general_detections.append({
#                         'class': class_name,
#                         'confidence': round(confidence, 4),
#                         'rank': i + 1
#                     })
            
#             if self.is_trained and self.classifier is not None:
#                 embeddings_scaled = self.scaler.transform([embeddings])
#                 prediction = self.classifier.predict(embeddings_scaled)[0]
#                 probabilities = self.classifier.predict_proba(embeddings_scaled)[0]
#                 confidence = float(np.max(probabilities))
                
#                 destructive_info = None
#                 for key, info in self.destructive_classes.items():
#                     if key.lower() in prediction.lower() or prediction.lower() in key.lower():
#                         destructive_info = info
#                         break
                
#                 if destructive_info is None:
#                     destructive_info = {'category': 'general', 'threshold_db': 55, 'severity': 'moderate'}
                
#                 return {
#                     'class': prediction,
#                     'confidence': confidence,
#                     'is_destructive': prediction.lower() in [k.lower() for k in self.destructive_classes.keys()],
#                     'destructive_info': destructive_info,
#                     'general_detections': general_detections,
#                     'method': 'yamnet_trans'
#                 }
#             else:
#                 return self._fallback_classification(waveform, general_detections)
#         except Exception as e:
#             logger.error(f"Classification error: {e}")
#             return self._fallback_classification(waveform)
    
#     def _fallback_classification(self, waveform, general_detections=None):
#         scores = self.get_scores(waveform)
#         if general_detections is None:
#             top_indices = np.argsort(scores)[-10:][::-1]
#             general_detections = []
#             for i, idx in enumerate(top_indices[:5]):
#                 confidence = float(scores[idx])
#                 if confidence > 0.05:
#                     class_name = self.class_names[idx] if idx < len(self.class_names) else f"Class_{idx}"
#                     general_detections.append({
#                         'class': class_name,
#                         'confidence': round(confidence, 4),
#                         'rank': i + 1
#                     })
        
#         destructive_found = None
#         for detection in general_detections:
#             for destructive_class, info in self.destructive_classes.items():
#                 if destructive_class.lower() in detection['class'].lower():
#                     destructive_found = {
#                         'class': destructive_class,
#                         'confidence': detection['confidence'],
#                         'destructive_info': info
#                     }
#                     break
#             if destructive_found:
#                 break
        
#         if destructive_found:
#             return {
#                 'class': destructive_found['class'],
#                 'confidence': destructive_found['confidence'],
#                 'is_destructive': True,
#                 'destructive_info': destructive_found['destructive_info'],
#                 'general_detections': general_detections,
#                 'method': 'enhanced_yamnet'
#             }
        
#         primary_sound = general_detections[0]['class'] if general_detections else 'ambient'
#         primary_confidence = general_detections[0]['confidence'] if general_detections else 0.5
#         return {
#             'class': primary_sound,
#             'confidence': primary_confidence,
#             'is_destructive': False,
#             'destructive_info': None,
#             'general_detections': general_detections,
#             'method': 'enhanced_yamnet'
#         }

# # ==================== DECIBEL FUNCTIONS ====================

# distance_compensator = DistanceCompensatedDecibel()

# def calculate_decibel(waveform, compensate_distance=True):
#     try:
#         rms = np.sqrt(np.mean(waveform**2))
#         if rms == 0:
#             return 0
#         raw_db = 94 + 20 * math.log10(rms + 1e-6)
#         raw_db = max(0, min(120, raw_db))
#         if compensate_distance:
#             true_db, estimated_distance = distance_compensator.calculate_true_db(waveform, raw_db)
#             return round(true_db, 1)
#         else:
#             return round(raw_db, 1)
#     except Exception as e:
#         logger.error(f"Decibel calculation error: {e}")
#         return 0

# def get_estimated_distance(waveform):
#     try:
#         rms = np.sqrt(np.mean(waveform**2))
#         if rms == 0:
#             return None
#         distance = distance_compensator.estimate_distance(waveform)
#         return round(distance, 1)
#     except:
#         return None

# def classify_noise_level(decibel, is_destructive=False):
#     decibel = max(0, min(120, decibel))
#     if decibel >= BARANGAY_CONFIG['critical_db']:
#         return {'level': 'Critical', 'value': 'red', 'description': 'Immediate violation', 'range': f'{BARANGAY_CONFIG["critical_db"]}+ dB'}
#     if is_destructive:
#         if decibel < 45:
#             return {'level': 'Low', 'value': 'green', 'description': 'Minor disturbance', 'range': '0-45 dB'}
#         elif decibel < 55:
#             return {'level': 'Moderate', 'value': 'yellow', 'description': 'Noticeable disturbance', 'range': '45-55 dB'}
#         elif decibel < 70:
#             return {'level': 'High', 'value': 'orange', 'description': 'Significant disturbance', 'range': '55-70 dB'}
#         else:
#             return {'level': 'Severe', 'value': 'red', 'description': 'Harmful noise level', 'range': '70+ dB'}
#     else:
#         if decibel < 35:
#             return {'level': 'Very Low', 'value': 'green', 'description': 'Very quiet', 'range': '0-35 dB'}
#         elif decibel < 50:
#             return {'level': 'Low', 'value': 'green', 'description': 'Mild disturbance', 'range': '35-50 dB'}
#         elif decibel < 65:
#             return {'level': 'Medium', 'value': 'yellow', 'description': 'Moderate noise', 'range': '50-65 dB'}
#         else:
#             return {'level': 'High', 'value': 'orange', 'description': 'Severe disturbance', 'range': '65+ dB'}

# def is_quiet_hours():
#     now = datetime.now()
#     current_hour = now.hour
#     return (current_hour >= BARANGAY_CONFIG['quiet_hours_start'] or current_hour < BARANGAY_CONFIG['quiet_hours_end'])

# # ==================== AUDIO PROCESSING ====================

# def load_audio(file_path):
#     try:
#         waveform, sr = librosa.load(file_path, sr=16000, mono=True, duration=30)
#         return waveform.astype(np.float32), sr
#     except Exception as e:
#         logger.error(f"Audio loading failed: {e}")
#         raise Exception(f"Failed to load audio: {str(e)}")

# # ==================== INITIALIZE YAMNet-TRANS ====================
# logger.info("=" * 60)
# logger.info("Loading Enhanced YAMNet-Trans for Barangay North Signal...")
# yamnet_trans = EnhancedYAMNetTrans()
# logger.info(f"Distance compensation enabled - Standard distance: {BARANGAY_CONFIG['standard_distance']}m")
# logger.info(f"Quiet hours: {BARANGAY_CONFIG['quiet_hours_start']}:00 - {BARANGAY_CONFIG['quiet_hours_end']}:00")

# # ==================== LOAD ML MODEL ====================
# ml_model = None
# ml_scaler = None

# try:
#     if os.path.exists('models/destructive_ml_model.pkl'):
#         ml_model = joblib.load('models/destructive_ml_model.pkl')
#         ml_scaler = joblib.load('models/destructive_ml_scaler.pkl')
#         logger.info("✅ ML model loaded successfully")
#     else:
#         logger.info("⚠️ ML model not found. Run train_ml_model.py first")
# except Exception as e:
#     logger.error(f"Failed to load ML model: {e}")

# def predict_with_ml(embedding):
#     if ml_model is None or ml_scaler is None:
#         return None, 0.5
#     try:
#         embedding_scaled = ml_scaler.transform([embedding])
#         prediction = ml_model.predict(embedding_scaled)[0]
#         confidence = ml_model.predict_proba(embedding_scaled)[0][1]
#         return bool(prediction), float(confidence)
#     except Exception as e:
#         logger.error(f"ML prediction error: {e}")
#         return None, 0.5

# # ==================== MAIN ANALYSIS FUNCTION ====================

# def analyze_audio_urban(audio_path, file_index=0):
#     try:
#         logger.info(f"🔍 Analyzing file {file_index}: {os.path.basename(audio_path)}")
        
#         waveform, sr = load_audio(audio_path)
#         decibel = calculate_decibel(waveform, compensate_distance=True)
#         estimated_distance = get_estimated_distance(waveform)
#         duration_seconds = len(waveform) / sr
#         quiet_hours = is_quiet_hours()
        
#         classification = yamnet_trans.classify_destructive_noise(waveform)
#         primary_sound = classification.get('class', 'unknown')
#         is_destructive_rules = classification.get('is_destructive', False)
#         destructive_info = classification.get('destructive_info', None)
#         general_detections = classification.get('general_detections', [])
        
#         embedding = yamnet_trans.get_embedding(waveform)
#         ml_is_destructive = False
#         ml_confidence = 0.5
        
#         if embedding is not None and ml_model is not None:
#             ml_is_destructive, ml_confidence = predict_with_ml(embedding)
#             logger.info(f"🤖 ML: {'DESTRUCTIVE' if ml_is_destructive else 'NOT'} ({ml_confidence:.1%})")
        
#         # ========== EXPLICIT KARAOKE DETECTION (Safety Net) ==========
#         karaoke_keywords = ['karaoke', 'singing', 'vocal', 'choir', 'pop music', 'rock music', 'dance music']
#         is_karaoke_detected = False
#         karaoke_confidence = 0
        
#         for detection in general_detections[:5]:
#             class_lower = detection['class'].lower()
#             for keyword in karaoke_keywords:
#                 if keyword in class_lower:
#                     is_karaoke_detected = True
#                     karaoke_confidence = detection['confidence']
#                     logger.info(f"🎤 Karaoke detected: {detection['class']} ({karaoke_confidence:.1%})")
#                     break
#             if is_karaoke_detected:
#                 break
        
#         # If karaoke detected, ensure it's treated as destructive during quiet hours
#         if is_karaoke_detected:
#             is_destructive_rules = True
#             if destructive_info is None:
#                 destructive_info = {'category': 'entertainment', 'threshold_db': 55, 'severity': 'moderate', 'quiet_hours_only': True}
        
#         # ========== EXPLICIT EMERGENCY VEHICLE EXCLUSION ==========
#         emergency_keywords = ['siren', 'ambulance', 'police', 'fire truck', 'fire engine', 'emergency vehicle']
#         is_emergency = False
#         emergency_type = None
        
#         for detection in general_detections[:5]:
#             class_lower = detection['class'].lower()
#             for keyword in emergency_keywords:
#                 if keyword in class_lower:
#                     is_emergency = True
#                     emergency_type = detection['class']
#                     logger.info(f"🚨 EMERGENCY VEHICLE DETECTED: {emergency_type} - NOT REPORTABLE")
#                     break
#             if is_emergency:
#                 break
        
#         if not is_emergency:
#             primary_lower = primary_sound.lower()
#             for keyword in emergency_keywords:
#                 if keyword in primary_lower:
#                     is_emergency = True
#                     emergency_type = primary_sound
#                     break
        
#         # If emergency vehicle - FORCE NOT reportable
#         if is_emergency:
#             logger.info(f"✅ EMERGENCY VEHICLE - NOT REPORTABLE")
#             result = {
#                 'success': True,
#                 'file_index': file_index,
#                 'detections': general_detections[:10],
#                 'decibel': decibel,
#                 'noise_level': {'level': 'Low', 'value': 'blue', 'description': '🚨 Emergency vehicle - Legitimate response - NOT reportable', 'range': 'N/A'},
#                 'duration_seconds': round(duration_seconds, 1),
#                 'distance': {
#                     'meters': estimated_distance,
#                     'category': 'Unknown' if not estimated_distance else 'Moderate',
#                     'description': f'Source ~{estimated_distance}m away' if estimated_distance else 'Distance unknown'
#                 } if estimated_distance else {'meters': None, 'category': 'Unknown', 'description': 'Distance unknown'},
#                 'classification': classification,
#                 'ml_prediction': {
#                     'is_destructive': False,
#                     'confidence': 0,
#                     'model_loaded': ml_model is not None
#                 },
#                 'is_destructive': False,
#                 'is_reportable': False,
#                 'reasons': [f"🚨 Emergency vehicle detected: {emergency_type} - Legitimate response - NOT reportable"],
#                 'recommendation': "✅ NO ACTION: Emergency vehicle responding to legitimate call",
#                 'severity': 0,
#                 'severity_name': "NONE"
#             }
#             return result
        
#         is_reportable = False
#         reasons = []
        
#         if quiet_hours:
#             legal_threshold = BARANGAY_CONFIG['residential_nighttime_db']
#             time_period = "REST HOURS (10PM-6AM)"
#         else:
#             legal_threshold = BARANGAY_CONFIG['residential_daytime_db']
#             time_period = "DAYTIME"
        
#         # LEVEL 1: CRITICAL SOUNDS
#         if is_destructive_rules and destructive_info:
#             if destructive_info.get('always_reportable') or destructive_info.get('severity') == 'critical':
#                 is_reportable = True
#                 reasons.append(f"🔴 CRITICAL: {primary_sound}")
        
#         # LEVEL 2: MOTORCYCLE & VEHICLE
#         elif any(keyword in primary_sound.lower() for keyword in ['motorcycle', 'motor', 'bike', 'engine', 'exhaust', 'racing']):
#             if quiet_hours:
#                 is_reportable = True
#                 reasons.append(f"🔴 VEHICLE NOISE DURING REST HOURS: {primary_sound} at {decibel}dB")
#             elif 'racing' in primary_sound.lower() or 'revving' in primary_sound.lower():
#                 is_reportable = True
#                 reasons.append(f"🔴 VEHICLE RACING/REVVING: {primary_sound} at {decibel}dB")
#             elif decibel > 65:
#                 is_reportable = True
#                 reasons.append(f"🟡 EXCESSIVELY LOUD VEHICLE: {decibel}dB")
#             elif ml_is_destructive and ml_confidence > 0.7:
#                 is_reportable = True
#                 reasons.append(f"🤖 ML: Destructive vehicle pattern detected")
        
#         # LEVEL 3: QUIET HOURS VIOLATION (includes karaoke)
#         elif is_destructive_rules and quiet_hours:
#             is_reportable = True
#             if is_karaoke_detected:
#                 reasons.append(f"🎤 KARAOKE DURING REST HOURS: {primary_sound} at {decibel}dB")
#             else:
#                 reasons.append(f"🟡 QUIET HOURS VIOLATION: {primary_sound} at {decibel}dB")
        
#         # LEVEL 4: EXCEEDS THRESHOLD
#         elif is_destructive_rules and destructive_info:
#             threshold = destructive_info.get('threshold_db', 55)
#             if decibel > threshold:
#                 is_reportable = True
#                 reasons.append(f"🟡 EXCESSIVE: {primary_sound} at {decibel}dB")
        
#         # LEVEL 5: ML HIGH CONFIDENCE
#         elif ml_is_destructive and ml_confidence > 0.8:
#             is_reportable = True
#             reasons.append(f"🤖 ML: Destructive pattern detected ({ml_confidence:.1%} confidence)")
        
#         # LEVEL 6: ML MODERATE + CONTEXT
#         elif ml_is_destructive and ml_confidence > 0.6:
#             if quiet_hours or decibel > 50:
#                 is_reportable = True
#                 reasons.append(f"🤖 ML+CONTEXT: Destructive pattern during {time_period}")
        
#         # LEVEL 7: DB THRESHOLD
#         elif decibel > legal_threshold:
#             is_reportable = True
#             reasons.append(f"Exceeds legal limit: {decibel}dB > {legal_threshold}dB")
        
#         # LEVEL 8: DISTANCE CONTEXT
#         elif estimated_distance and estimated_distance > 15 and decibel > 40:
#             is_reportable = True
#             reasons.append(f"Source {estimated_distance}m away - disturbing multiple residences")
        
#         # Recommendation
#         if is_reportable:
#             if destructive_info and destructive_info.get('severity') == 'critical':
#                 recommendation = "🚨 EMERGENCY: Dispatch barangay tanod immediately!"
#             elif any(keyword in primary_sound.lower() for keyword in ['motorcycle', 'motor', 'exhaust']) and quiet_hours:
#                 recommendation = "🔴 MOTORCYCLE VIOLATION: Issue citation for rest hours violation."
#             elif quiet_hours and is_karaoke_detected:
#                 recommendation = "🎤 KARAOKE VIOLATION: Issue citation for quiet hours violation."
#             elif quiet_hours:
#                 recommendation = "📋 VIOLATION: Quiet hours violation. Issue citation."
#             elif ml_is_destructive and ml_confidence > 0.8:
#                 recommendation = "🤖 AI ANALYSIS: Destructive noise detected. Issue citation."
#             else:
#                 recommendation = "📋 REPORTABLE: File complaint with barangay."
#         else:
#             if decibel > 50:
#                 recommendation = "👀 MONITOR: Approaching limit. Document if sustained."
#             else:
#                 recommendation = "✅ NO ACTION: Within legal limits."
        
#         # Severity
#         if is_reportable:
#             if destructive_info and destructive_info.get('severity') == 'critical':
#                 severity_value, severity_name = 4, "CRITICAL"
#             elif quiet_hours:
#                 severity_value, severity_name = 3, "HIGH"
#             elif ml_is_destructive and ml_confidence > 0.8:
#                 severity_value, severity_name = 3, "HIGH"
#             else:
#                 severity_value, severity_name = 2, "MODERATE"
#         else:
#             severity_value, severity_name = 0, "NONE"
        
#         noise_classification = classify_noise_level(decibel, is_destructive_rules or ml_is_destructive)
        
#         logger.info(f"✅ Result: {primary_sound} | {decibel}dB | Reportable:{is_reportable}")
        
#         result = {
#             'success': True,
#             'file_index': file_index,
#             'detections': general_detections[:10],
#             'decibel': decibel,
#             'noise_level': noise_classification,
#             'duration_seconds': round(duration_seconds, 1),
#             'distance': {
#                 'meters': estimated_distance,
#                 'category': 'Unknown' if not estimated_distance else 'Moderate',
#                 'description': f'Source ~{estimated_distance}m away' if estimated_distance else 'Distance unknown'
#             } if estimated_distance else {'meters': None, 'category': 'Unknown', 'description': 'Distance unknown'},
#             'classification': classification,
#             'ml_prediction': {
#                 'is_destructive': ml_is_destructive,
#                 'confidence': ml_confidence,
#                 'model_loaded': ml_model is not None
#             },
#             'is_destructive': is_destructive_rules or ml_is_destructive,
#             'is_reportable': is_reportable,
#             'reasons': reasons,
#             'recommendation': recommendation,
#             'severity': severity_value,
#             'severity_name': severity_name
#         }
        
#         return result
        
#     except Exception as e:
#         logger.error(f"❌ Analysis failed: {e}")
#         return {'success': False, 'error': str(e)}

# # ==================== ROUTES ====================

# @app.route('/health', methods=['GET'])
# def health_check():
#     return jsonify({
#         'status': 'healthy',
#         'model': 'YAMNet-Trans',
#         'yamnet_classes': len(yamnet_trans.class_names),
#         'classifier_trained': yamnet_trans.is_trained,
#         'distance_compensation': True,
#         'standard_distance_meters': BARANGAY_CONFIG['standard_distance'],
#         'quiet_hours': f"{BARANGAY_CONFIG['quiet_hours_start']}:00 - {BARANGAY_CONFIG['quiet_hours_end']}:00",
#         'destructive_classes': len(DESTRUCTIVE_NOISE_CLASSES),
#         'ml_model_loaded': ml_model is not None,
#         'timestamp': datetime.now().isoformat()
#     })

# @app.route('/analyze', methods=['POST'])
# def analyze():
#     start_time = time.time()
#     temp_files = []
    
#     try:
#         files_received = request.files.getlist('audio') if 'audio' in request.files else []
        
#         if not files_received:
#             return jsonify({'success': False, 'error': 'No files received'}), 400
        
#         logger.info(f"📁 Received {len(files_received)} file(s)")
        
#         results = []
#         for idx, audio_file in enumerate(files_received):
#             try:
#                 temp_path = os.path.join(tempfile.gettempdir(), secure_filename(f"file_{idx}_{audio_file.filename}"))
#                 audio_file.save(temp_path)
#                 result = analyze_audio_urban(temp_path, idx)
#                 results.append(result)
#                 temp_files.append(temp_path)
#             except Exception as e:
#                 results.append({'success': False, 'file_index': idx, 'error': str(e)})
        
#         processing_time = time.time() - start_time
#         reportable_count = sum(1 for r in results if r.get('is_reportable', False))
        
#         if len(results) == 1:
#             response = {**results[0], 'processing_time': round(processing_time, 2), 'reportable_count': reportable_count}
#         else:
#             response = {'success': True, 'files_processed': len(results), 'results': results, 
#                        'reportable_count': reportable_count, 'processing_time': round(processing_time, 2)}
        
#         return jsonify(response)
            
#     except Exception as e:
#         return jsonify({'success': False, 'error': str(e)}), 500
#     finally:
#         for temp_path in temp_files:
#             try:
#                 if temp_path and os.path.exists(temp_path):
#                     os.remove(temp_path)
#             except:
#                 pass

# @app.route('/train', methods=['POST'])
# def train_classifier():
#     try:
#         yamnet_trans.train_classifier()
#         return jsonify({'success': True, 'is_trained': yamnet_trans.is_trained})
#     except Exception as e:
#         return jsonify({'success': False, 'error': str(e)}), 500

# @app.route('/destructive-classes', methods=['GET'])
# def get_destructive_classes():
#     return jsonify({'success': True, 'classes': list(DESTRUCTIVE_NOISE_CLASSES.keys()), 'count': len(DESTRUCTIVE_NOISE_CLASSES)})

# @app.route('/ml/status', methods=['GET'])
# def ml_status():
#     return jsonify({'model_loaded': ml_model is not None, 'ready': ml_model is not None})

# @app.route('/ml/predict', methods=['POST'])
# def ml_predict():
#     if 'audio' not in request.files:
#         return jsonify({'error': 'No audio file'}), 400
#     if ml_model is None:
#         return jsonify({'error': 'ML model not trained'}), 400
    
#     audio_file = request.files['audio']
#     temp_path = None
#     try:
#         temp_path = os.path.join(tempfile.gettempdir(), secure_filename(audio_file.filename))
#         audio_file.save(temp_path)
#         waveform, sr = load_audio(temp_path)
#         embedding = yamnet_trans.get_embedding(waveform)
#         if embedding is None:
#             return jsonify({'error': 'Failed to extract embedding'}), 500
#         is_destructive, confidence = predict_with_ml(embedding)
#         return jsonify({'is_destructive': is_destructive, 'confidence': confidence, 'confidence_percent': f"{confidence:.1%}"})
#     except Exception as e:
#         return jsonify({'error': str(e)}), 500
#     finally:
#         if temp_path and os.path.exists(temp_path):
#             os.unlink(temp_path)

# # ==================== MAIN ====================
# if __name__ == '__main__':
#     print("\n" + "=" * 70)
#     print("🏛️ BARANGAY NORTH SIGNAL - COMPLETE NOISE MONITORING SYSTEM")
#     print("=" * 70)
#     print(f"📍 Location: Barangay North Signal, Taguig City")
#     print(f"🔊 Daytime Limit: {BARANGAY_CONFIG['residential_daytime_db']} dB")
#     print(f"🔇 Nighttime Limit: {BARANGAY_CONFIG['residential_nighttime_db']} dB")
#     print(f"⏰ Rest Hours: {BARANGAY_CONFIG['quiet_hours_start']}:00 - {BARANGAY_CONFIG['quiet_hours_end']}:00")
#     print(f"📏 Standard Distance: {BARANGAY_CONFIG['standard_distance']} meters")
#     print(f"⚠️ Critical Threshold: {BARANGAY_CONFIG['critical_db']} dB")
#     print("=" * 70)
#     print(f"✅ Destructive classes: {len(DESTRUCTIVE_NOISE_CLASSES)}")
#     print(f"🤖 ML Model loaded: {ml_model is not None}")
#     print("=" * 70)
#     print("Endpoints:")
#     print("   POST /analyze         - Main analysis (ML + Rules)")
#     print("   POST /ml/predict      - Pure ML prediction")
#     print("   GET  /health          - System status")
#     print("=" * 70)
    
#     app.run(host='0.0.0.0', port=5001, debug=True, threaded=True)   


# from flask import Flask, request, jsonify
# from flask_cors import CORS
# import tensorflow as tf
# import tensorflow_hub as hub
# import librosa
# import numpy as np
# import csv
# import os
# import tempfile
# import time
# import traceback
# import math
# import ssl
# import warnings
# import logging
# from datetime import datetime
# from werkzeug.utils import secure_filename
# import joblib
# from scipy.signal import hilbert, find_peaks

# warnings.filterwarnings('ignore')

# # ==================== FLASK APP ====================
# app = Flask(__name__)
# CORS(app)
# app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024

# # ==================== LOGGING ====================
# os.makedirs('logs', exist_ok=True)
# os.makedirs('models', exist_ok=True)

# # Fix Unicode encoding for Windows console
# import sys
# if sys.platform == 'win32':
#     sys.stdout.reconfigure(encoding='utf-8', errors='replace')
#     sys.stderr.reconfigure(encoding='utf-8', errors='replace')

# logging.basicConfig(
#     level=logging.INFO,
#     format='%(asctime)s - %(levelname)s - %(message)s',
#     handlers=[
#         logging.FileHandler(f'logs/barangay_sintral_{datetime.now().strftime("%Y%m%d")}.log', encoding='utf-8'),
#         logging.StreamHandler(sys.stdout)
#     ]
# )
# logger = logging.getLogger(__name__)

# # ==================== SSL AND TF SETTINGS ====================
# try:
#     ssl._create_default_https_context = ssl._create_unverified_context
# except:
#     pass

# os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
# os.environ['TFHUB_CACHE_DIR'] = 'tfhub_cache'
# os.makedirs('tfhub_cache', exist_ok=True)

# # ==================== BARANGAY SINTRA SIGNAL CONFIG ====================
# BARANGAY_CONFIG = {
#     'name': 'Barangay Sintra Signal',
#     'quiet_hours_start': 22,
#     'quiet_hours_end': 6,
#     'residential_daytime_db_at_10m': 55,
#     'residential_nighttime_db_at_10m': 45,
#     'critical_db_at_10m': 80,
#     'standard_distance': 10.0,
#     'ambient_threshold_db': 40,
#     'duration_threshold_seconds': 30,  # Noise lasting >30 seconds gets additional scrutiny
#     'persistent_noise_threshold': 60   # Persistent noise >60 seconds is more severe
# }

# # ==================== EXEMPT SOUNDS WITH REASONS (NEVER REPORTABLE) ====================
# EXEMPT_SOUNDS = {
#     # Silence/Ambient
#     'silence': {'reason': 'Silence or very quiet ambient sound - No noise violation', 'category': 'ambient'},
#     'ambient': {'reason': 'Normal ambient background sound - Not a noise violation', 'category': 'ambient'},
#     'background': {'reason': 'Background noise - Acceptable ambient sound', 'category': 'ambient'},
#     'quiet': {'reason': 'Quiet ambient sound - Within normal limits', 'category': 'ambient'},
#     'white noise': {'reason': 'White noise - Ambient background sound', 'category': 'ambient'},
    
#     # Baby/children
#     'baby': {'reason': 'Natural infant crying - Exempt from noise ordinance', 'category': 'natural'},
#     'cry': {'reason': 'Natural emotional expression - Not subject to noise regulation', 'category': 'natural'},
#     'infant': {'reason': 'Infant sounds are exempt - Uncontrollable natural behavior', 'category': 'natural'},
#     'child cry': {'reason': 'Child crying - Natural expression, not a noise violation', 'category': 'natural'},
#     'toddler': {'reason': 'Toddler sounds - Exempt as normal child behavior', 'category': 'natural'},
    
#     # Religious sounds
#     'prayer': {'reason': 'Religious prayer - Protected by freedom of religion', 'category': 'religious'},
#     'azan': {'reason': 'Islamic call to prayer - Protected religious practice', 'category': 'religious'},
#     'adhan': {'reason': 'Islamic call to prayer - Constitutionally protected', 'category': 'religious'},
#     'call to prayer': {'reason': 'Religious observance - Protected by religious freedom laws', 'category': 'religious'},
#     'church bell': {'reason': 'Church bells - Traditional religious practice, exempt', 'category': 'religious'},
#     'mosque': {'reason': 'Mosque religious activities - Protected by religious freedom', 'category': 'religious'},
#     'temple bell': {'reason': 'Temple bell ringing - Religious ceremony, exempt', 'category': 'religious'},
#     'mass': {'reason': 'Religious service - Exempt from noise complaint', 'category': 'religious'},
#     'sermon': {'reason': 'Religious preaching - Protected speech and religion', 'category': 'religious'},
#     'worship': {'reason': 'Worship activity - Exempt under religious freedom', 'category': 'religious'},
    
#     # Emergency vehicles
#     'siren': {'reason': 'Emergency vehicle siren - Legitimate public safety response', 'category': 'emergency'},
#     'ambulance': {'reason': 'Ambulance emergency response - Exempt from noise regulation', 'category': 'emergency'},
#     'police': {'reason': 'Police vehicle - Emergency response, not reportable', 'category': 'emergency'},
#     'fire truck': {'reason': 'Fire truck - Emergency response, exempt', 'category': 'emergency'},
    
#     # Natural phenomena
#     'thunder': {'reason': 'Thunder - Natural phenomenon, not a noise violation', 'category': 'natural'},
#     'rain': {'reason': 'Rain - Natural weather event, not reportable', 'category': 'natural'},
#     'storm': {'reason': 'Storm - Natural occurrence, exempt from noise ordinance', 'category': 'natural'},
#     'wind': {'reason': 'Wind - Natural weather phenomenon', 'category': 'natural'},
    
#     # Normal ambient sounds
#     'footsteps': {'reason': 'Footsteps - Normal everyday sound', 'category': 'ambient'},
#     'talking': {'reason': 'Normal conversation - Exempt as regular human activity', 'category': 'ambient'},
#     'conversation': {'reason': 'Normal conversation - Not subject to noise regulation', 'category': 'ambient'},
#     'bird': {'reason': 'Bird sounds - Natural wildlife, exempt', 'category': 'nature'},
#     'bird singing': {'reason': 'Bird singing - Natural wildlife, exempt', 'category': 'nature'},
#     'cricket': {'reason': 'Cricket sounds - Natural insect sounds, exempt', 'category': 'nature'},
# }

# # ==================== WEAPON DETECTION (ALWAYS REPORTABLE - OVERRIDES EVERYTHING) ====================
# WEAPON_KEYWORDS = {
#     'gunshot': {'reason': 'GUNSHOT DETECTED - Public safety hazard - IMMEDIATE REPORT REQUIRED', 'severity': 'CRITICAL'},
#     'gunfire': {'reason': 'GUNFIRE DETECTED - Active shooting hazard - EMERGENCY RESPONSE NEEDED', 'severity': 'CRITICAL'},
#     'explosion': {'reason': 'EXPLOSION DETECTED - Dangerous incident - REPORT IMMEDIATELY', 'severity': 'CRITICAL'},
#     'blast': {'reason': 'BLAST DETECTED - Explosive hazard - URGENT', 'severity': 'CRITICAL'},
#     'firearm': {'reason': 'FIREARM DETECTED - Weapon discharge - REPORT TO POLICE', 'severity': 'CRITICAL'},
#     'rifle': {'reason': 'RIFLE SHOT DETECTED - Weapon discharge - EMERGENCY', 'severity': 'CRITICAL'},
#     'pistol': {'reason': 'PISTOL SHOT DETECTED - Weapon discharge - EMERGENCY', 'severity': 'CRITICAL'},
#     'shotgun': {'reason': 'SHOTGUN BLAST DETECTED - Weapon discharge - EMERGENCY', 'severity': 'CRITICAL'},
#     'machine gun': {'reason': 'MACHINE GUN DETECTED - Automatic weapon - EXTREME HAZARD', 'severity': 'CRITICAL'},
#     'automatic weapon': {'reason': 'AUTOMATIC WEAPON DETECTED - Extreme public safety hazard', 'severity': 'CRITICAL'},
#     'fireworks': {'reason': 'FIREWORKS DETECTED - Illegal without permit - Report to barangay', 'severity': 'HIGH'},
#     'cannon': {'reason': 'CANNON/EXPLOSION DETECTED - Serious hazard', 'severity': 'CRITICAL'},
# }

# # ==================== ALWAYS REPORTABLE SOUNDS (Regardless of dB or distance) ====================
# ALWAYS_REPORTABLE_SOUNDS = {
#     'screaming': {'reason': 'Screaming - Possible distress or danger, investigate', 'severity': 'HIGH'},
#     'help': {'reason': 'Cry for help - Potential emergency situation', 'severity': 'CRITICAL'},
#     'car alarm': {'reason': 'Car alarm - Persistent disturbance, reportable', 'severity': 'MODERATE'},
#     'burglar alarm': {'reason': 'Burglar alarm - Security concern, reportable', 'severity': 'MODERATE'},
# }

# # ==================== ACCURATE DISTANCE ESTIMATION ====================
# class AccurateDistanceEstimator:
#     def __init__(self):
#         self.reference_distance = BARANGAY_CONFIG['standard_distance']
    
#     def estimate_distance_accurate(self, waveform, sample_rate=16000):
#         try:
#             frame_length = int(sample_rate * 0.025)
#             hop_length = int(sample_rate * 0.010)
#             rms = librosa.feature.rms(y=waveform, frame_length=frame_length, hop_length=hop_length)[0]
            
#             envelope = np.abs(waveform)
#             peaks, _ = find_peaks(envelope, height=np.max(envelope) * 0.3, distance=sample_rate*0.1)
            
#             if len(peaks) > 0:
#                 attack_idx = peaks[0]
#             else:
#                 attack_idx = 0
            
#             if len(waveform) > sample_rate:
#                 decay_segment = waveform[attack_idx:attack_idx + sample_rate*2] if attack_idx + sample_rate*2 < len(waveform) else waveform[attack_idx:]
#                 decay_envelope = np.abs(decay_segment)
#                 max_amp = np.max(decay_envelope) + 1e-6
#                 decay_db = 20 * np.log10(decay_envelope / max_amp)
#                 below_60 = np.where(decay_db < -60)[0]
#                 rt60 = below_60[0] / sample_rate if len(below_60) > 0 else 0.5
#             else:
#                 rt60 = 0.3
            
#             if rt60 < 0.1:
#                 distance_est = 1.0
#             elif rt60 < 0.2:
#                 distance_est = 3.0
#             elif rt60 < 0.35:
#                 distance_est = 7.0
#             elif rt60 < 0.5:
#                 distance_est = 12.0
#             elif rt60 < 0.7:
#                 distance_est = 18.0
#             else:
#                 distance_est = 25.0
            
#             spec = np.abs(np.fft.rfft(waveform))
#             freqs = np.fft.rfftfreq(len(waveform), 1/sample_rate)
#             high_freq_energy = np.sum(spec[freqs > 3000])
#             low_freq_energy = np.sum(spec[freqs < 500]) + 1e-6
#             hf_ratio = high_freq_energy / (low_freq_energy + high_freq_energy + 1e-6)
            
#             if hf_ratio > 0.3:
#                 distance_est *= 0.6
#             elif hf_ratio > 0.2:
#                 distance_est *= 0.8
#             elif hf_ratio < 0.05:
#                 distance_est *= 1.5
#             elif hf_ratio < 0.1:
#                 distance_est *= 1.2
            
#             return min(max(distance_est, 0.5), 30.0)
#         except Exception as e:
#             logger.warning(f"Distance estimation failed: {e}")
#             return 5.0

# # ==================== ACCURATE DECIBEL MEASUREMENT ====================
# class AccurateDecibelMeter:
#     def __init__(self):
#         self.distance_estimator = AccurateDistanceEstimator()
#         self.calibration_offset = 0
    
#     def measure_spl(self, waveform, sample_rate=16000, compensate_distance=True):
#         try:
#             rms = np.sqrt(np.mean(waveform**2))
#             if rms < 1e-6:
#                 return 0, None
            
#             if self.calibration_offset != 0:
#                 rms = rms * (10 ** self.calibration_offset)
            
#             db_at_source = 94 + 20 * np.log10(rms + 1e-6)
#             db_at_source = max(0, min(130, db_at_source))
            
#             if compensate_distance:
#                 distance = self.distance_estimator.estimate_distance_accurate(waveform, sample_rate)
#                 if distance > 0:
#                     distance_correction = 20 * np.log10(distance)
#                     db_at_10m = db_at_source - distance_correction + 20
#                     db_at_10m = max(0, min(120, db_at_10m))
#                 else:
#                     db_at_10m = db_at_source
#                     distance = 1.0
#                 return round(db_at_10m, 1), round(distance, 1)
#             else:
#                 return round(db_at_source, 1), 1.0
#         except Exception as e:
#             logger.error(f"SPL measurement error: {e}")
#             return 0, None

# decibel_meter = AccurateDecibelMeter()
# distance_estimator = AccurateDistanceEstimator()

# # ==================== HELPER FUNCTIONS ====================
# def calculate_decibel_at_standard_distance(waveform):
#     db_at_10m, distance = decibel_meter.measure_spl(waveform, compensate_distance=True)
#     return db_at_10m, distance

# def get_estimated_distance_accurate(waveform):
#     return distance_estimator.estimate_distance_accurate(waveform)

# def calculate_expected_db_at_distance(db_at_10m, target_distance):
#     return db_at_10m + 20 * np.log10(10 / target_distance)

# def is_quiet_hours():
#     now = datetime.now()
#     current_hour = now.hour
#     return (current_hour >= BARANGAY_CONFIG['quiet_hours_start'] or current_hour < BARANGAY_CONFIG['quiet_hours_end'])

# def get_duration_category(duration_seconds):
#     """Categorize duration for reporting"""
#     if duration_seconds < 10:
#         return "brief", "Short duration"
#     elif duration_seconds < 30:
#         return "moderate", "Moderate duration"
#     elif duration_seconds < 60:
#         return "prolonged", "Prolonged duration"
#     else:
#         return "persistent", "Persistent/Long duration"

# def classify_noise_level(db_at_10m, is_reportable):
#     if is_reportable:
#         if db_at_10m >= BARANGAY_CONFIG['critical_db_at_10m']:
#             return {'level': 'Critical', 'value': 'critical', 'description': 'Harmful noise level - Immediate action required'}
#         elif db_at_10m >= 70:
#             return {'level': 'High', 'value': 'red', 'description': 'Severe disturbance - Reportable'}
#         elif db_at_10m >= 55:
#             return {'level': 'Medium', 'value': 'yellow', 'description': 'Moderate noise'}
#         else:
#             return {'level': 'Low', 'value': 'green', 'description': 'Mild disturbance'}
#     else:
#         return {'level': 'Low', 'value': 'green', 'description': 'Normal ambient sound'}

# # ==================== LOAD YAMNet AND CLASS NAMES ====================
# logger.info("=" * 60)
# logger.info(f"Loading YAMNet for {BARANGAY_CONFIG['name']}...")

# yamnet = hub.load('https://tfhub.dev/google/yamnet/1')
# logger.info("YAMNet loaded successfully")

# yamnet_classes = []
# class_map_path = "yamnet_class_map.csv"
# if not os.path.exists(class_map_path):
#     import urllib.request
#     url = "https://raw.githubusercontent.com/tensorflow/models/master/research/audioset/yamnet/yamnet_class_map.csv"
#     urllib.request.urlretrieve(url, class_map_path)

# with open(class_map_path, 'r', encoding='utf-8') as f:
#     reader = csv.reader(f)
#     next(reader)
#     for row in reader:
#         if len(row) >= 3:
#             yamnet_classes.append(row[2])

# logger.info(f"Loaded {len(yamnet_classes)} YAMNet classes")

# # ==================== LOAD TRAINED ML MODEL ====================
# ml_model = None
# ml_scaler = None

# try:
#     if os.path.exists('models/yamnet_full_model.pkl'):
#         ml_model = joblib.load('models/yamnet_full_model.pkl')
#         ml_scaler = joblib.load('models/yamnet_full_scaler.pkl')
#         logger.info("Full YAMNet model loaded")
#     else:
#         logger.info("No ML model found")
# except Exception as e:
#     logger.error(f"Failed to load ML model: {e}")

# def predict_with_ml(waveform, db_at_10m, distance):
#     if ml_model is None or ml_scaler is None:
#         return None, 0.5
#     try:
#         scores, _, _ = yamnet(waveform)
#         avg_scores = np.mean(scores, axis=0)
#         norm_decibel = min(db_at_10m / 100, 1.0)
#         norm_distance = min(distance / 100, 1.0) if distance else 0.5
#         features = np.concatenate([avg_scores, [norm_decibel], [norm_distance]])
#         features_scaled = ml_scaler.transform(features.reshape(1, -1))
#         prediction = ml_model.predict(features_scaled)[0]
#         confidence = ml_model.predict_proba(features_scaled)[0][1]
#         return bool(prediction), float(confidence)
#     except Exception as e:
#         logger.error(f"ML prediction error: {e}")
#         return None, 0.5

# # ==================== AUDIO PROCESSING ====================
# def load_audio(file_path):
#     waveform, sr = librosa.load(file_path, sr=16000, mono=True, duration=30)
#     return waveform.astype(np.float32), sr

# # ==================== MAIN ANALYSIS FUNCTION ====================
# def analyze_audio(audio_path, file_index=0):
#     try:
#         logger.info(f"Analyzing file {file_index}: {os.path.basename(audio_path)}")
        
#         # Load audio
#         waveform, sr = load_audio(audio_path)
        
#         # Calculate ACCURATE decibel (normalized to 10 meters standard)
#         db_at_10m, estimated_distance = calculate_decibel_at_standard_distance(waveform)
        
#         if estimated_distance is None:
#             estimated_distance = distance_estimator.estimate_distance_accurate(waveform)
        
#         duration_seconds = len(waveform) / sr
#         quiet_hours = is_quiet_hours()
#         duration_category, duration_description = get_duration_category(duration_seconds)
        
#         # Get YAMNet predictions
#         scores, _, _ = yamnet(waveform)
#         avg_scores = np.mean(scores, axis=0)
        
#         top_indices = np.argsort(avg_scores)[-10:][::-1]
#         detections = []
#         for idx in top_indices[:10]:
#             if idx < len(yamnet_classes):
#                 class_name = yamnet_classes[idx]
#             else:
#                 class_name = f"Class_{idx}"
#             detections.append({
#                 'class': class_name,
#                 'confidence': float(avg_scores[idx]),
#                 'rank': len(detections) + 1
#             })
        
#         top_sound = detections[0]['class'].lower() if detections else 'unknown'
#         top_confidence = detections[0]['confidence'] if detections else 0
        
#         db_at_1m = calculate_expected_db_at_distance(db_at_10m, 1)
#         db_at_5m = calculate_expected_db_at_distance(db_at_10m, 5)
#         db_at_20m = calculate_expected_db_at_distance(db_at_10m, 20)
        
#         # ========== PRIORITY 0: SILENCE/AMBIENT CHECK ==========
#         if db_at_10m < BARANGAY_CONFIG['ambient_threshold_db']:
#             logger.info(f"Low volume detected: {db_at_10m}dB - NOT reportable")
#             return {
#                 'success': True,
#                 'file_index': file_index,
#                 'detections': detections,
#                 'decibel': db_at_10m,
#                 'normalized_spl_db': db_at_10m,
#                 'decibel_at_1m': round(db_at_1m, 1),
#                 'decibel_at_5m': round(db_at_5m, 1),
#                 'decibel_at_10m': db_at_10m,
#                 'decibel_at_20m': round(db_at_20m, 1),
#                 'distance': {'meters': round(estimated_distance, 1), 'category': 'Ambient', 'description': f'Background ambient sound at {db_at_10m} dB'},
#                 'duration_seconds': round(duration_seconds, 1),
#                 'duration_category': duration_category,
#                 'noise_level': {'level': 'Ambient', 'value': 'green', 'description': 'Normal ambient sound - Not reportable'},
#                 'ml_prediction': {'is_reportable': False, 'confidence': 0, 'model_loaded': ml_model is not None},
#                 'is_reportable': False,
#                 'reasons': ['Normal ambient sound or silence - No noise violation', f'Volume: {db_at_10m} dB (below {BARANGAY_CONFIG["ambient_threshold_db"]} dB threshold)'],
#                 'recommendation': 'NO ACTION: Within normal ambient levels',
#                 'severity_name': 'NONE',
#                 'quiet_hours': quiet_hours,
#                 'top_sound': 'Ambient/Silence',
#                 'timestamp': datetime.now().isoformat(),
#                 'processing_time': 0
#             }
        
#         # ========== PRIORITY 1: WEAPON DETECTION (ALWAYS REPORTABLE - OVERRIDES EVERYTHING) ==========
#         is_weapon = False
#         weapon_type = None
#         weapon_reason = None
#         weapon_severity = None
        
#         for detection in detections[:10]:
#             class_lower = detection['class'].lower()
#             for keyword, info in WEAPON_KEYWORDS.items():
#                 if keyword in class_lower:
#                     is_weapon = True
#                     weapon_type = detection['class']
#                     weapon_reason = info['reason']
#                     weapon_severity = info['severity']
#                     logger.info(f"🚨 WEAPON DETECTED: {weapon_type} (confidence: {detection['confidence']:.1%}) - IMMEDIATE REPORT REQUIRED")
#                     break
#             if is_weapon:
#                 break
        
#         if is_weapon:
#             return {
#                 'success': True,
#                 'file_index': file_index,
#                 'detections': detections,
#                 'decibel': db_at_10m,
#                 'normalized_spl_db': db_at_10m,
#                 'decibel_at_1m': round(db_at_1m, 1),
#                 'decibel_at_5m': round(db_at_5m, 1),
#                 'decibel_at_10m': db_at_10m,
#                 'decibel_at_20m': round(db_at_20m, 1),
#                 'distance': {'meters': round(estimated_distance, 1), 'category': 'Weapon Discharge', 'description': f'Weapon detected at ~{estimated_distance}m'},
#                 'duration_seconds': round(duration_seconds, 1),
#                 'duration_category': duration_category,
#                 'noise_level': {'level': 'CRITICAL', 'value': 'critical', 'description': 'WEAPON/EXPLOSION DETECTED'},
#                 'ml_prediction': {'is_reportable': True, 'confidence': 1.0, 'model_loaded': ml_model is not None},
#                 'is_reportable': True,
#                 'reasons': [
#                     f"🚨 {weapon_reason}",
#                     f"Detected sound: {weapon_type}",
#                     f"This is a PUBLIC SAFETY HAZARD - Report IMMEDIATELY to barangay and police",
#                     f"Volume at source is extremely high regardless of measured {db_at_10m} dB at 10m",
#                     f"Estimated distance: ~{estimated_distance}m"
#                 ],
#                 'recommendation': "🚨 EMERGENCY: Report to barangay and police IMMEDIATELY - Public safety hazard",
#                 'severity_name': weapon_severity,
#                 'quiet_hours': quiet_hours,
#                 'top_sound': weapon_type,
#                 'timestamp': datetime.now().isoformat(),
#                 'processing_time': 0
#             }
        
#         # ========== CHECK FOR EXEMPT SOUNDS ==========
#         is_exempt = False
#         exempt_reason = None
#         for detection in detections[:5]:
#             class_lower = detection['class'].lower()
#             for keyword, info in EXEMPT_SOUNDS.items():
#                 if keyword in class_lower:
#                     is_exempt = True
#                     exempt_reason = info['reason']
#                     logger.info(f"EXEMPT SOUND: {detection['class']} - {exempt_reason}")
#                     break
#             if is_exempt:
#                 break
        
#         # ========== CHECK FOR ALWAYS REPORTABLE SOUNDS ==========
#         is_always_reportable = False
#         always_reason = None
#         always_severity = None
#         if not is_exempt:
#             for detection in detections[:5]:
#                 class_lower = detection['class'].lower()
#                 for keyword, info in ALWAYS_REPORTABLE_SOUNDS.items():
#                     if keyword in class_lower:
#                         is_always_reportable = True
#                         always_reason = info['reason']
#                         always_severity = info['severity']
#                         logger.info(f"ALWAYS REPORTABLE: {detection['class']} - {always_reason}")
#                         break
#                 if is_always_reportable:
#                     break
        
#         # ========== IDENTIFY SOUND CATEGORY ==========
#         entertainment_keywords = ['karaoke', 'singing', 'music', 'concert', 'party', 'choir', 'chorus', 'band', 'dj']
#         construction_keywords = ['jackhammer', 'drilling', 'construction', 'hammer', 'saw', 'power tool', 'chainsaw']
#         vehicle_keywords = ['motorcycle', 'car horn', 'engine', 'exhaust', 'revving', 'racing', 'vehicle']
#         animal_keywords = ['dog bark', 'dog howl', 'rooster', 'barking']
#         ambient_keywords = ['conversation', 'talking', 'speech', 'laughter', 'footstep']
        
#         is_entertainment = any(kw in top_sound for kw in entertainment_keywords)
#         is_construction = any(kw in top_sound for kw in construction_keywords)
#         is_vehicle = any(kw in top_sound for kw in vehicle_keywords)
#         is_animal = any(kw in top_sound for kw in animal_keywords)
#         is_ambient = any(kw in top_sound for kw in ambient_keywords)
        
#         # ML Model prediction
#         ml_is_reportable, ml_confidence = predict_with_ml(waveform, db_at_10m, estimated_distance)
        
#         # ========== DETERMINE REPORTABLE STATUS ==========
#         is_reportable = False
#         reasons = []
        
#         if is_exempt:
#             is_reportable = False
#             reasons.append(f"Exempt: {exempt_reason}")
#             recommendation = "NO ACTION: This sound is exempt from noise regulations"
#             severity_name = "NONE"
        
#         elif is_always_reportable:
#             is_reportable = True
#             reasons.append(f"Reportable: {always_reason}")
#             recommendation = "URGENT: Report immediately to barangay officials"
#             severity_name = always_severity
#             # Add duration reason if prolonged
#             if duration_category in ['prolonged', 'persistent']:
#                 reasons.append(f"Duration: {duration_description} ({round(duration_seconds)} seconds) - Increases severity")
        
#         elif is_entertainment:
#             if quiet_hours:
#                 is_reportable = True
#                 reasons.append(f"Entertainment sound during quiet hours: {top_sound}")
#                 reasons.append(f"Volume at 10m: {db_at_10m} dB")
#                 reasons.append(f"Distance: ~{estimated_distance}m from source")
#                 if duration_seconds > BARANGAY_CONFIG['duration_threshold_seconds']:
#                     reasons.append(f"Duration: {duration_description} ({round(duration_seconds)} seconds) - Prolonged disturbance")
#                 recommendation = "REPORTABLE: Entertainment noise during quiet hours"
#                 severity_name = "HIGH" if db_at_10m > 60 or duration_seconds > 60 else "MODERATE"
#             else:
#                 if db_at_10m > 65:
#                     is_reportable = True
#                     reasons.append(f"Excessively loud entertainment: {db_at_10m} dB at 10m")
#                     if duration_seconds > 30:
#                         reasons.append(f"Duration: {duration_description} ({round(duration_seconds)} seconds)")
#                     recommendation = "REPORTABLE: Excessive entertainment noise"
#                     severity_name = "MODERATE"
#                 else:
#                     is_reportable = False
#                     recommendation = "NO ACTION: Acceptable daytime entertainment"
#                     severity_name = "NONE"
        
#         elif is_construction:
#             if quiet_hours:
#                 is_reportable = True
#                 reasons.append(f"Construction during quiet hours: {top_sound}")
#                 if duration_seconds > 30:
#                     reasons.append(f"Duration: {duration_description} ({round(duration_seconds)} seconds)")
#                 recommendation = "REPORTABLE: Construction during rest hours"
#                 severity_name = "HIGH"
#             else:
#                 is_reportable = False
#                 recommendation = "NO ACTION: Construction during allowed hours"
#                 severity_name = "NONE"
        
#         elif is_vehicle:
#             if quiet_hours:
#                 is_reportable = True
#                 reasons.append(f"Vehicle noise during quiet hours: {top_sound}")
#                 if duration_seconds > 30:
#                     reasons.append(f"Duration: {duration_description} ({round(duration_seconds)} seconds)")
#                 recommendation = "REPORTABLE: Vehicle disturbance during rest hours"
#                 severity_name = "HIGH"
#             elif db_at_10m > 70:
#                 is_reportable = True
#                 reasons.append(f"Excessively loud vehicle: {db_at_10m} dB at 10m")
#                 recommendation = "REPORTABLE: Excessive vehicle noise"
#                 severity_name = "MODERATE"
#             else:
#                 is_reportable = False
#                 recommendation = "NO ACTION: Normal vehicle noise"
#                 severity_name = "NONE"
        
#         elif is_animal:
#             if quiet_hours and db_at_10m > 50:
#                 is_reportable = True
#                 reasons.append(f"Animal disturbance during quiet hours: {top_sound}")
#                 if duration_seconds > 60:
#                     reasons.append(f"Duration: Persistent barking/animal noise for {round(duration_seconds)} seconds")
#                 recommendation = "REPORTABLE: Animal noise disturbance"
#                 severity_name = "MODERATE"
#             else:
#                 is_reportable = False
#                 recommendation = "NO ACTION: Normal animal sounds"
#                 severity_name = "NONE"
        
#         elif is_ambient:
#             is_reportable = False
#             reasons.append(f"Normal conversation/ambient sound: {top_sound}")
#             recommendation = "NO ACTION: Normal human activity"
#             severity_name = "NONE"
        
#         elif ml_is_reportable is not None:
#             is_reportable = ml_is_reportable
#             if is_reportable:
#                 reasons.append(f"AI detected unusual noise pattern ({ml_confidence:.1%} confidence)")
#                 if duration_seconds > 30:
#                     reasons.append(f"Duration: {duration_description} ({round(duration_seconds)} seconds)")
#                 recommendation = "REPORTABLE: Investigate further"
#                 severity_name = "MODERATE"
#             else:
#                 recommendation = "NO ACTION: Within acceptable limits"
#                 severity_name = "NONE"
        
#         else:
#             threshold = BARANGAY_CONFIG['residential_nighttime_db_at_10m'] if quiet_hours else BARANGAY_CONFIG['residential_daytime_db_at_10m']
#             if db_at_10m > threshold:
#                 is_reportable = True
#                 reasons.append(f"Exceeds {'nighttime' if quiet_hours else 'daytime'} limit: {db_at_10m} dB > {threshold} dB at 10m")
#                 if duration_seconds > 30:
#                     reasons.append(f"Duration: {duration_description} ({round(duration_seconds)} seconds)")
#                 recommendation = "REPORTABLE: Noise violation"
#                 severity_name = "MODERATE"
#             else:
#                 recommendation = "NO ACTION: Within limits"
#                 severity_name = "NONE"
        
#         # Add duration reason for reportable sounds if not already added
#         if is_reportable and not any('Duration' in r for r in reasons):
#             if duration_seconds > BARANGAY_CONFIG['duration_threshold_seconds']:
#                 reasons.append(f"Duration: {duration_description} ({round(duration_seconds)} seconds) - Prolonged disturbance increases violation severity")
        
#         # Add volume and distance context
#         if is_reportable:
#             reasons.append(f"Volume at 10m: {db_at_10m} dB")
#             reasons.append(f"Source distance: ~{estimated_distance}m")
#             reasons.append(f"Estimated volume at 1m: ~{db_at_1m:.0f} dB")
        
#         noise_level = classify_noise_level(db_at_10m, is_reportable)
        
#         logger.info(f"Result: {top_sound} | {db_at_10m}dB | Distance:{estimated_distance}m | Duration:{round(duration_seconds)}s | Reportable:{is_reportable}")
        
#         return {
#             'success': True,
#             'file_index': file_index,
#             'detections': detections,
#             'decibel': db_at_10m,
#             'normalized_spl_db': db_at_10m - 3,
#             'decibel_at_1m': round(db_at_1m, 1),
#             'decibel_at_5m': round(db_at_5m, 1),
#             'decibel_at_10m': db_at_10m,
#             'decibel_at_20m': round(db_at_20m, 1),
#             'distance': {
#                 'meters': round(estimated_distance, 1),
#                 'category': 'Very Close' if estimated_distance < 3 else
#                            'Close' if estimated_distance < 7 else
#                            'Moderate' if estimated_distance < 15 else
#                            'Far' if estimated_distance < 25 else 'Very Far',
#                 'description': f'Source is approximately {estimated_distance:.0f} meters away'
#             },
#             'duration_seconds': round(duration_seconds, 1),
#             'duration_category': duration_category,
#             'duration_description': duration_description,
#             'noise_level': noise_level,
#             'ml_prediction': {
#                 'is_reportable': ml_is_reportable,
#                 'confidence': ml_confidence,
#                 'model_loaded': ml_model is not None
#             },
#             'is_reportable': is_reportable,
#             'reasons': reasons if reasons else (['Reportable noise detected'] if is_reportable else ['No violation detected']),
#             'recommendation': recommendation,
#             'severity_name': severity_name,
#             'quiet_hours': quiet_hours,
#             'top_sound': top_sound,
#             'top_confidence': top_confidence,
#             'timestamp': datetime.now().isoformat()
#         }
        
#     except Exception as e:
#         logger.error(f"Analysis failed: {e}")
#         logger.error(traceback.format_exc())
#         return {'success': False, 'file_index': file_index, 'error': str(e)}

# # ==================== ROUTES ====================

# @app.route('/api/ai/health', methods=['GET'])
# @app.route('/health', methods=['GET'])
# def health_check():
#     return jsonify({
#         'status': 'healthy',
#         'barangay': BARANGAY_CONFIG['name'],
#         'yamnet_classes': len(yamnet_classes),
#         'ml_model_loaded': ml_model is not None,
#         'distance_compensation': True,
#         'standard_distance_meters': BARANGAY_CONFIG['standard_distance'],
#         'ambient_threshold_db': BARANGAY_CONFIG['ambient_threshold_db'],
#         'duration_threshold_seconds': BARANGAY_CONFIG['duration_threshold_seconds'],
#         'quiet_hours': f"{BARANGAY_CONFIG['quiet_hours_start']}:00 - {BARANGAY_CONFIG['quiet_hours_end']}:00",
#         'daytime_limit_at_10m': BARANGAY_CONFIG['residential_daytime_db_at_10m'],
#         'nighttime_limit_at_10m': BARANGAY_CONFIG['residential_nighttime_db_at_10m'],
#         'critical_db_at_10m': BARANGAY_CONFIG['critical_db_at_10m'],
#         'exempt_sounds_count': len(EXEMPT_SOUNDS),
#         'weapon_sounds_count': len(WEAPON_KEYWORDS),
#         'always_reportable_count': len(ALWAYS_REPORTABLE_SOUNDS),
#         'timestamp': datetime.now().isoformat()
#     })

# @app.route('/api/ai/analyze', methods=['POST'])
# @app.route('/analyze', methods=['POST'])
# def analyze_endpoint():
#     start_time = time.time()
#     temp_files = []
    
#     try:
#         if 'audio' not in request.files:
#             return jsonify({'success': False, 'error': 'No audio file provided'}), 400
        
#         audio_file = request.files['audio']
#         if audio_file.filename == '':
#             return jsonify({'success': False, 'error': 'Empty filename'}), 400
        
#         logger.info(f"Received file: {audio_file.filename}")
        
#         temp_path = os.path.join(tempfile.gettempdir(), secure_filename(f"audio_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{audio_file.filename}"))
#         audio_file.save(temp_path)
#         temp_files.append(temp_path)
        
#         result = analyze_audio(temp_path, 0)
#         result['processing_time'] = round(time.time() - start_time, 2)
        
#         return jsonify(result)
            
#     except Exception as e:
#         logger.error(f"Analysis error: {e}")
#         logger.error(traceback.format_exc())
#         return jsonify({'success': False, 'error': str(e)}), 500
#     finally:
#         for temp_path in temp_files:
#             try:
#                 if temp_path and os.path.exists(temp_path):
#                     os.remove(temp_path)
#             except:
#                 pass

# @app.route('/api/ai/ml/status', methods=['GET'])
# @app.route('/ml/status', methods=['GET'])
# def ml_status():
#     return jsonify({
#         'model_loaded': ml_model is not None,
#         'model_type': 'Full (521 classes + decibel + distance)' if ml_model else None,
#         'ready': ml_model is not None
#     })

# # ==================== MAIN ====================
# if __name__ == '__main__':
#     print("\n" + "=" * 70)
#     print(f"BARANGAY SINTRA SIGNAL - COMPLETE NOISE MONITORING SYSTEM")
#     print("=" * 70)
#     print(f"Barangay: {BARANGAY_CONFIG['name']}")
#     print(f"Ambient Threshold: {BARANGAY_CONFIG['ambient_threshold_db']} dB (below this = silence/ambient)")
#     print(f"Daytime Limit at 10m: {BARANGAY_CONFIG['residential_daytime_db_at_10m']} dB")
#     print(f"Nighttime Limit at 10m: {BARANGAY_CONFIG['residential_nighttime_db_at_10m']} dB")
#     print(f"Critical at 10m: {BARANGAY_CONFIG['critical_db_at_10m']} dB")
#     print(f"Duration Threshold: {BARANGAY_CONFIG['duration_threshold_seconds']} seconds")
#     print(f"Rest Hours: {BARANGAY_CONFIG['quiet_hours_start']}:00 - {BARANGAY_CONFIG['quiet_hours_end']}:00")
#     print(f"Standard Distance: {BARANGAY_CONFIG['standard_distance']} meters")
#     print("=" * 70)
#     print(f"YAMNet classes: {len(yamnet_classes)}")
#     print(f"ML Model loaded: {ml_model is not None}")
#     if ml_model:
#         print(f"   Model features: 521 YAMNet classes + Decibel + Distance")
#     print(f"Weapon detection: {len(WEAPON_KEYWORDS)} types (ALWAYS REPORTABLE)")
#     print(f"Exempt sounds: {len(EXEMPT_SOUNDS)} types")
#     print(f"Always reportable: {len(ALWAYS_REPORTABLE_SOUNDS)} types")
#     print("=" * 70)
#     print("Endpoints:")
#     print("   POST /api/ai/analyze      - Main analysis (ML + Rules)")
#     print("   GET  /api/ai/health       - System status")
#     print("   GET  /api/ai/ml/status    - ML model status")
#     print("=" * 70)
    
#     app.run(host='0.0.0.0', port=5001, debug=True, threaded=True)

from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
import tensorflow_hub as hub
import librosa
import numpy as np
import csv
import os
import tempfile
import time
import traceback
import math
import ssl
import warnings
import logging
from datetime import datetime
from werkzeug.utils import secure_filename
import joblib
from scipy.signal import hilbert, find_peaks
import json

warnings.filterwarnings('ignore')

# ==================== FLASK APP ====================
app = Flask(__name__)
CORS(app)
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024

# ==================== LOGGING ====================
os.makedirs('logs', exist_ok=True)
os.makedirs('models', exist_ok=True)

import sys
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(f'logs/barangay_sintral_{datetime.now().strftime("%Y%m%d")}.log', encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# ==================== SSL AND TF SETTINGS ====================
try:
    ssl._create_default_https_context = ssl._create_unverified_context
except:
    pass

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TFHUB_CACHE_DIR'] = 'tfhub_cache'
os.makedirs('tfhub_cache', exist_ok=True)

# ==================== BARANGAY SINTRA SIGNAL CONFIG ====================
BARANGAY_CONFIG = {
    'name': 'Barangay Sintra Signal',
    'quiet_hours_start': 22,
    'quiet_hours_end': 6,
    'residential_daytime_db_at_10m': 55,
    'residential_nighttime_db_at_10m': 45,
    'critical_db_at_10m': 80,
    'standard_distance': 10.0,
    'ambient_threshold_db': 40,
    'duration_threshold_seconds': 30,
    'persistent_noise_threshold': 60
}

# ==================== EXEMPT SOUNDS ====================
EXEMPT_SOUNDS = {
    # Silence/Ambient
    'silence': {'reason': 'Silence or very quiet ambient sound', 'category': 'ambient'},
    'ambient': {'reason': 'Normal ambient background sound', 'category': 'ambient'},
    'background': {'reason': 'Background noise - Acceptable', 'category': 'ambient'},
    
    # Human natural sounds (NOT reportable)
    'baby': {'reason': 'Natural infant crying - Exempt', 'category': 'natural'},
    'cry': {'reason': 'Natural emotional expression', 'category': 'natural'},
    'cough': {'reason': 'Coughing - Natural bodily function, not reportable', 'category': 'natural'},
    'coughing': {'reason': 'Coughing - Normal human physiological response', 'category': 'natural'},
    'sneeze': {'reason': 'Sneezing - Natural bodily function, exempt', 'category': 'natural'},
    'yawn': {'reason': 'Yawning - Normal human behavior', 'category': 'natural'},
    'laugh': {'reason': 'Laughter - Normal human expression', 'category': 'ambient'},
    'laughter': {'reason': 'Laughter - Normal human expression', 'category': 'ambient'},
    
    # Religious sounds
    'prayer': {'reason': 'Religious prayer - Protected by law', 'category': 'religious'},
    'azan': {'reason': 'Islamic call to prayer - Protected', 'category': 'religious'},
    'church bell': {'reason': 'Church bells - Religious practice', 'category': 'religious'},
    
    # Emergency
    'siren': {'reason': 'Emergency vehicle - Legitimate response', 'category': 'emergency'},
    'ambulance': {'reason': 'Ambulance - Emergency response', 'category': 'emergency'},
    
    # Natural
    'thunder': {'reason': 'Thunder - Natural phenomenon', 'category': 'natural'},
    'rain': {'reason': 'Rain - Natural weather event', 'category': 'natural'},
    
    # Normal ambient
    'footsteps': {'reason': 'Footsteps - Normal everyday sound', 'category': 'ambient'},
    'bird': {'reason': 'Bird sounds - Natural wildlife', 'category': 'nature'},
}


# ==================== WEAPON DETECTION ====================
WEAPON_KEYWORDS = {
    'gunshot': {'reason': 'GUNSHOT - Public safety hazard', 'severity': 'CRITICAL'},
    'gunfire': {'reason': 'GUNFIRE - Active shooting hazard', 'severity': 'CRITICAL'},
    'explosion': {'reason': 'EXPLOSION - Dangerous incident', 'severity': 'CRITICAL'},
    'fireworks': {'reason': 'FIREWORKS - Illegal without permit', 'severity': 'HIGH'},
}

# ==================== ALWAYS REPORTABLE ====================
ALWAYS_REPORTABLE_SOUNDS = {
    'screaming': {'reason': 'Screaming - Possible distress', 'severity': 'HIGH'},
    'car alarm': {'reason': 'Car alarm - Persistent disturbance', 'severity': 'MODERATE'},
}

# ==================== NOISE LEVEL HELPER FUNCTION ====================
def get_noise_level(severity_name, is_reportable, decibel):
    """Generate noise_level object based on severity and decibel"""
    if not is_reportable:
        if decibel < 30:
            return {
                'level': 'Very Low',
                'value': 'green',
                'description': 'Very quiet ambient sound',
                'range': f'{decibel} dB'
            }
        else:
            return {
                'level': 'Low',
                'value': 'green',
                'description': 'Normal ambient sound - Not reportable',
                'range': f'{decibel} dB'
            }
    
    # Reportable sounds
    if severity_name == 'CRITICAL':
        return {
            'level': 'Critical',
            'value': 'critical',
            'description': 'Harmful noise level - Immediate action required',
            'range': f'{decibel} dB'
        }
    elif severity_name == 'HIGH':
        return {
            'level': 'High',
            'value': 'red',
            'description': 'Severe disturbance - Reportable',
            'range': f'{decibel} dB'
        }
    elif severity_name == 'MODERATE':
        return {
            'level': 'Medium',
            'value': 'yellow',
            'description': 'Moderate noise - Reportable',
            'range': f'{decibel} dB'
        }
    else:
        return {
            'level': 'Low',
            'value': 'green',
            'description': 'Mild disturbance',
            'range': f'{decibel} dB'
        }

# ==================== DISTANCE ESTIMATION ====================
class AccurateDistanceEstimator:
    def __init__(self):
        self.reference_distance = BARANGAY_CONFIG['standard_distance']
    
    def estimate_distance_accurate(self, waveform, sample_rate=16000):
        try:
            envelope = np.abs(waveform)
            peaks, _ = find_peaks(envelope, height=np.max(envelope) * 0.3, distance=sample_rate*0.1)
            attack_idx = peaks[0] if len(peaks) > 0 else 0
            
            if len(waveform) > sample_rate:
                decay_segment = waveform[attack_idx:attack_idx + sample_rate*2] if attack_idx + sample_rate*2 < len(waveform) else waveform[attack_idx:]
                decay_envelope = np.abs(decay_segment)
                max_amp = np.max(decay_envelope) + 1e-6
                decay_db = 20 * np.log10(decay_envelope / max_amp)
                below_60 = np.where(decay_db < -60)[0]
                rt60 = below_60[0] / sample_rate if len(below_60) > 0 else 0.5
            else:
                rt60 = 0.3
            
            if rt60 < 0.1:
                distance_est = 1.0
            elif rt60 < 0.2:
                distance_est = 3.0
            elif rt60 < 0.35:
                distance_est = 7.0
            elif rt60 < 0.5:
                distance_est = 12.0
            elif rt60 < 0.7:
                distance_est = 18.0
            else:
                distance_est = 25.0
            
            spec = np.abs(np.fft.rfft(waveform))
            freqs = np.fft.rfftfreq(len(waveform), 1/sample_rate)
            high_freq_energy = np.sum(spec[freqs > 3000])
            low_freq_energy = np.sum(spec[freqs < 500]) + 1e-6
            hf_ratio = high_freq_energy / (low_freq_energy + high_freq_energy + 1e-6)
            
            if hf_ratio > 0.3:
                distance_est *= 0.6
            elif hf_ratio > 0.2:
                distance_est *= 0.8
            elif hf_ratio < 0.05:
                distance_est *= 1.5
            elif hf_ratio < 0.1:
                distance_est *= 1.2
            
            return min(max(distance_est, 0.5), 30.0)
        except Exception as e:
            return 5.0

class AccurateDecibelMeter:
    def __init__(self):
        self.distance_estimator = AccurateDistanceEstimator()
    
    def measure_spl(self, waveform, sample_rate=16000, compensate_distance=True):
        try:
            rms = np.sqrt(np.mean(waveform**2))
            if rms < 1e-6:
                return 0, None
            
            db_at_source = 94 + 20 * np.log10(rms + 1e-6)
            db_at_source = max(0, min(130, db_at_source))
            
            if compensate_distance:
                distance = self.distance_estimator.estimate_distance_accurate(waveform, sample_rate)
                if distance > 0:
                    distance_correction = 20 * np.log10(distance)
                    db_at_10m = db_at_source - distance_correction + 20
                    db_at_10m = max(0, min(120, db_at_10m))
                else:
                    db_at_10m = db_at_source
                    distance = 1.0
                return round(db_at_10m, 1), round(distance, 1)
            else:
                return round(db_at_source, 1), 1.0
        except Exception as e:
            return 0, None

decibel_meter = AccurateDecibelMeter()
distance_estimator = AccurateDistanceEstimator()

# ==================== HELPER FUNCTIONS ====================
def calculate_decibel_at_standard_distance(waveform):
    return decibel_meter.measure_spl(waveform, compensate_distance=True)

def calculate_expected_db_at_distance(db_at_10m, target_distance):
    return db_at_10m + 20 * np.log10(10 / target_distance)

def is_quiet_hours():
    now = datetime.now()
    current_hour = now.hour
    return (current_hour >= BARANGAY_CONFIG['quiet_hours_start'] or current_hour < BARANGAY_CONFIG['quiet_hours_end'])

def get_duration_category(duration_seconds):
    if duration_seconds < 10:
        return "brief", "Brief duration"
    elif duration_seconds < 30:
        return "moderate", "Moderate duration"
    elif duration_seconds < 60:
        return "prolonged", "Prolonged duration"
    else:
        return "persistent", "Persistent/Long duration"

# ==================== LOAD YAMNet ====================
logger.info("=" * 60)
logger.info(f"Loading YAMNet for {BARANGAY_CONFIG['name']}...")

yamnet = hub.load('https://tfhub.dev/google/yamnet/1')
logger.info("YAMNet loaded successfully")

yamnet_classes = []
class_map_path = "yamnet_class_map.csv"
if not os.path.exists(class_map_path):
    import urllib.request
    url = "https://raw.githubusercontent.com/tensorflow/models/master/research/audioset/yamnet/yamnet_class_map.csv"
    urllib.request.urlretrieve(url, class_map_path)

with open(class_map_path, 'r', encoding='utf-8') as f:
    reader = csv.reader(f)
    next(reader)
    for row in reader:
        if len(row) >= 3:
            yamnet_classes.append(row[2])

logger.info(f"Loaded {len(yamnet_classes)} YAMNet classes")

# ==================== LOAD ML MODEL ====================
ml_model = None
ml_scaler = None

try:
    if os.path.exists('models/yamnet_full_model.pkl'):
        ml_model = joblib.load('models/yamnet_full_model.pkl')
        ml_scaler = joblib.load('models/yamnet_full_scaler.pkl')
        logger.info("Full YAMNet model loaded")
    else:
        logger.info("No ML model found")
except Exception as e:
    logger.error(f"Failed to load ML model: {e}")

def load_audio(file_path):
    waveform, sr = librosa.load(file_path, sr=16000, mono=True, duration=30)
    return waveform.astype(np.float32), sr

# ==================== MAIN ANALYSIS FUNCTION ====================
def analyze_audio(audio_path, file_index=0):
    try:
        logger.info(f"🔍 Analyzing file {file_index}: {os.path.basename(audio_path)}")
        
        waveform, sr = load_audio(audio_path)
        db_at_10m, estimated_distance = calculate_decibel_at_standard_distance(waveform)
        
        if estimated_distance is None:
            estimated_distance = distance_estimator.estimate_distance_accurate(waveform)
        
        duration_seconds = len(waveform) / sr
        quiet_hours = is_quiet_hours()
        duration_category, duration_description = get_duration_category(duration_seconds)
        
        scores, _, _ = yamnet(waveform)
        avg_scores = np.mean(scores, axis=0)
        
        top_indices = np.argsort(avg_scores)[-10:][::-1]
        detections = []
        for idx in top_indices[:10]:
            if idx < len(yamnet_classes):
                class_name = yamnet_classes[idx]
            else:
                class_name = f"Class_{idx}"
            detections.append({
                'class': class_name,
                'confidence': float(avg_scores[idx]),
                'rank': len(detections) + 1
            })
        
        top_sound = detections[0]['class'].lower() if detections else 'unknown'
        top_confidence = detections[0]['confidence'] if detections else 0
        
        db_at_1m = calculate_expected_db_at_distance(db_at_10m, 1)
        db_at_5m = calculate_expected_db_at_distance(db_at_10m, 5)
        db_at_20m = calculate_expected_db_at_distance(db_at_10m, 20)
        
        # ========== PRIORITY 1: AMBIENT/SILENCE ==========
        if db_at_10m < BARANGAY_CONFIG['ambient_threshold_db']:
            logger.info(f"📊 RESULT: Ambient/Silence | {db_at_10m}dB | NOT REPORTABLE")
            return {
                'success': True,
                'file_index': file_index,
                'detections': detections,
                'decibel': db_at_10m,
                'distance': {'meters': round(estimated_distance, 1)},
                'duration_seconds': round(duration_seconds, 1),
                'is_reportable': False,
                'reasons': ['Normal ambient sound - Not reportable'],
                'recommendation': 'NO ACTION: Within normal ambient levels',
                'severity_name': 'NONE',
                'noise_level': get_noise_level('NONE', False, db_at_10m),
                'quiet_hours': quiet_hours,
                'top_sound': 'Ambient/Silence',
                'timestamp': datetime.now().isoformat()
            }
        
        # ========== PRIORITY 2: WEAPON DETECTION ==========
        is_weapon = False
        weapon_type = None
        weapon_reason = None
        weapon_severity = None
        
        for detection in detections[:10]:
            class_lower = detection['class'].lower()
            for keyword, info in WEAPON_KEYWORDS.items():
                if keyword in class_lower:
                    is_weapon = True
                    weapon_type = detection['class']
                    weapon_reason = info['reason']
                    weapon_severity = info['severity']
                    logger.info(f"🔫 WEAPON DETECTED: {weapon_type} (Confidence: {detection['confidence']:.1%})")
                    break
            if is_weapon:
                break
        
        if is_weapon:
            logger.info(f"📊 RESULT: WEAPON DETECTED - {weapon_type} | {db_at_10m}dB | REPORTABLE (CRITICAL)")
            return {
                'success': True,
                'file_index': file_index,
                'detections': detections,
                'is_weapon': True,
                'decibel': db_at_10m,
                'distance': {'meters': round(estimated_distance, 1)},
                'duration_seconds': round(duration_seconds, 1),
                'is_reportable': True,
                'reasons': [weapon_reason, f"Detected: {weapon_type}", f"Distance: ~{estimated_distance}m"],
                'recommendation': "🚨 EMERGENCY: Report to barangay and police IMMEDIATELY",
                'severity_name': weapon_severity,
                'noise_level': get_noise_level(weapon_severity, True, db_at_10m),
                'quiet_hours': quiet_hours,
                'top_sound': f"WEAPON: {weapon_type.upper()}",
                'timestamp': datetime.now().isoformat()
            }
        
        # ========== PRIORITY 3: EXEMPT SOUNDS ==========
        is_exempt = False
        exempt_reason = None
        for detection in detections[:5]:
            class_lower = detection['class'].lower()
            for keyword, info in EXEMPT_SOUNDS.items():
                if keyword in class_lower:
                    is_exempt = True
                    exempt_reason = info['reason']
                    logger.info(f"✅ EXEMPT SOUND: {detection['class']} - {exempt_reason}")
                    break
            if is_exempt:
                break
        
        if is_exempt:
            logger.info(f"📊 RESULT: Exempt Sound | {db_at_10m}dB | NOT REPORTABLE")
            return {
                'success': True,
                'file_index': file_index,
                'detections': detections,
                'decibel': db_at_10m,
                'distance': {'meters': round(estimated_distance, 1)},
                'duration_seconds': round(duration_seconds, 1),
                'is_reportable': False,
                'reasons': [f"Exempt: {exempt_reason}"],
                'recommendation': "NO ACTION: This sound is exempt from noise regulations",
                'severity_name': 'NONE',
                'noise_level': get_noise_level('NONE', False, db_at_10m),
                'quiet_hours': quiet_hours,
                'top_sound': detections[0]['class'] if detections else 'Unknown',
                'timestamp': datetime.now().isoformat()
            }
        
        # ========== PRIORITY 4: SOUND CATEGORY ANALYSIS ==========
        is_reportable = False
        reasons = []
        recommendation = "NO ACTION"
        severity_name = "NONE"
        
        # Speech detection (with duration)
        speech_keywords = ['speech', 'talking', 'conversation', 'voice', 'speaking', 'talk', 'narration', 'podcast', 'lecture', 'human voice']
        is_speech = any(kw in top_sound for kw in speech_keywords)
        
        if is_speech:
            if quiet_hours:
                if duration_seconds > BARANGAY_CONFIG['persistent_noise_threshold']:
                    is_reportable = True
                    reasons.append(f"Persistent speech/talking during rest hours: {round(duration_seconds)} seconds")
                    reasons.append("Prolonged conversation during quiet hours disturbs sleep - Reportable")
                    recommendation = "📋 REPORTABLE: Persistent speech during rest hours - File complaint"
                    severity_name = "HIGH"
                    logger.info(f"📢 SPEECH: Persistent ({round(duration_seconds)}s) during QUIET HOURS - REPORTABLE (HIGH)")
                elif duration_seconds > BARANGAY_CONFIG['duration_threshold_seconds']:
                    is_reportable = True
                    reasons.append(f"Prolonged speech/talking during rest hours: {round(duration_seconds)} seconds")
                    reasons.append("Extended conversation during quiet hours is reportable")
                    recommendation = "📋 REPORTABLE: Extended speech during quiet hours"
                    severity_name = "MODERATE"
                    logger.info(f"📢 SPEECH: Prolonged ({round(duration_seconds)}s) during QUIET HOURS - REPORTABLE (MODERATE)")
                else:
                    is_reportable = False
                    reasons.append(f"Brief speech during rest hours ({round(duration_seconds)} seconds)")
                    reasons.append("Brief conversation - Not reportable")
                    recommendation = "✅ NO ACTION: Brief conversation, no violation"
                    severity_name = "NONE"
                    logger.info(f"📢 SPEECH: Brief ({round(duration_seconds)}s) during QUIET HOURS - NOT REPORTABLE")
            else:
                is_reportable = False
                reasons.append(f"Daytime speech - Not reportable")
                recommendation = "✅ NO ACTION: Normal conversation"
                severity_name = "NONE"
                logger.info(f"📢 SPEECH: Daytime - NOT REPORTABLE")
        
        # Entertainment detection (Karaoke, Music)
        elif any(kw in top_sound for kw in ['karaoke', 'singing', 'music', 'concert', 'party', 'choir', 'chorus']):
            if quiet_hours:
                is_reportable = True
                reasons.append(f"Entertainment sound during quiet hours: {top_sound}")
                if duration_seconds > 30:
                    reasons.append(f"Duration: {round(duration_seconds)} seconds")
                recommendation = "📋 REPORTABLE: Entertainment noise during rest hours"
                severity_name = "HIGH" if duration_seconds > 60 else "MODERATE"
                logger.info(f"🎤 ENTERTAINMENT: {top_sound} during QUIET HOURS - REPORTABLE")
            else:
                if db_at_10m > 65:
                    is_reportable = True
                    reasons.append(f"Excessively loud entertainment: {db_at_10m} dB")
                    recommendation = "📋 REPORTABLE: Excessive entertainment noise"
                    severity_name = "MODERATE"
                    logger.info(f"🎤 ENTERTAINMENT: Excessively loud ({db_at_10m}dB) - REPORTABLE")
                else:
                    is_reportable = False
                    recommendation = "✅ NO ACTION: Acceptable entertainment noise"
                    severity_name = "NONE"
                    logger.info(f"🎤 ENTERTAINMENT: Normal level - NOT REPORTABLE")
        
        # Construction detection
        elif any(kw in top_sound for kw in ['jackhammer', 'drilling', 'construction', 'hammer']):
            if quiet_hours:
                is_reportable = True
                reasons.append(f"Construction during quiet hours: {top_sound}")
                recommendation = "📋 REPORTABLE: Construction during rest hours"
                severity_name = "HIGH"
                logger.info(f"🏗️ CONSTRUCTION during QUIET HOURS - REPORTABLE")
            else:
                is_reportable = False
                recommendation = "✅ NO ACTION: Construction during allowed hours"
                severity_name = "NONE"
                logger.info(f"🏗️ CONSTRUCTION during DAYTIME - NOT REPORTABLE")
        
        # Vehicle detection
        elif any(kw in top_sound for kw in ['motorcycle', 'car horn', 'engine', 'exhaust']):
            if quiet_hours:
                is_reportable = True
                reasons.append(f"Vehicle noise during quiet hours: {top_sound}")
                recommendation = "📋 REPORTABLE: Vehicle disturbance during rest hours"
                severity_name = "HIGH"
                logger.info(f"🚗 VEHICLE NOISE during QUIET HOURS - REPORTABLE")
            elif db_at_10m > 70:
                is_reportable = True
                reasons.append(f"Excessively loud vehicle: {db_at_10m} dB")
                recommendation = "📋 REPORTABLE: Excessive vehicle noise"
                severity_name = "MODERATE"
                logger.info(f"🚗 VEHICLE: Excessively loud ({db_at_10m}dB) - REPORTABLE")
            else:
                is_reportable = False
                recommendation = "✅ NO ACTION: Normal vehicle noise"
                severity_name = "NONE"
                logger.info(f"🚗 VEHICLE: Normal level - NOT REPORTABLE")
        
        # Animal detection
        elif any(kw in top_sound for kw in ['dog bark', 'dog howl', 'rooster']):
            if quiet_hours and db_at_10m > 50:
                is_reportable = True
                reasons.append(f"Animal disturbance during quiet hours: {top_sound}")
                if duration_seconds > 60:
                    reasons.append(f"Persistent barking: {round(duration_seconds)} seconds")
                recommendation = "📋 REPORTABLE: Animal noise disturbance"
                severity_name = "MODERATE"
                logger.info(f"🐕 ANIMAL NOISE during QUIET HOURS ({db_at_10m}dB) - REPORTABLE")
            else:
                is_reportable = False
                recommendation = "✅ NO ACTION: Normal animal sounds"
                severity_name = "NONE"
                logger.info(f"🐕 ANIMAL NOISE - NOT REPORTABLE")
        
        # Fallback: dB threshold
        else:
            threshold = BARANGAY_CONFIG['residential_nighttime_db_at_10m'] if quiet_hours else BARANGAY_CONFIG['residential_daytime_db_at_10m']
            if db_at_10m > threshold:
                is_reportable = True
                reasons.append(f"Exceeds limit: {db_at_10m} dB > {threshold} dB")
                recommendation = "📋 REPORTABLE: Noise violation"
                severity_name = "MODERATE"
                logger.info(f"⚠️ UNKNOWN SOUND: Exceeds threshold ({db_at_10m}dB > {threshold}dB) - REPORTABLE")
            else:
                recommendation = "✅ NO ACTION: Within limits"
                severity_name = "NONE"
                logger.info(f"⚠️ UNKNOWN SOUND: Within limits ({db_at_10m}dB) - NOT REPORTABLE")
        
        # Add volume and distance for reportable sounds
        if is_reportable:
            reasons.append(f"Volume at 10m: {db_at_10m} dB")
            reasons.append(f"Distance: ~{estimated_distance}m")
        
        logger.info(f"📊 FINAL RESULT: {top_sound} | {db_at_10m}dB | Distance:{estimated_distance}m | Duration:{round(duration_seconds)}s | Reportable:{is_reportable} | Severity:{severity_name}")
        
        return {
            'success': True,
            'file_index': file_index,
            'detections': detections,
            'decibel': db_at_10m,
            'decibel_at_1m': round(db_at_1m, 1),
            'decibel_at_5m': round(db_at_5m, 1),
            'decibel_at_10m': db_at_10m,
            'decibel_at_20m': round(db_at_20m, 1),
            'distance': {'meters': round(estimated_distance, 1)},
            'duration_seconds': round(duration_seconds, 1),
            'duration_category': duration_category,
            'is_reportable': is_reportable,
            'reasons': reasons,
            'recommendation': recommendation,
            'severity_name': severity_name,
            'noise_level': get_noise_level(severity_name, is_reportable, db_at_10m),
            'quiet_hours': quiet_hours,
            'top_sound': top_sound,
            'top_confidence': top_confidence,
            'timestamp': datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"❌ Analysis failed: {e}")
        logger.error(traceback.format_exc())
        return {'success': False, 'error': str(e)}

# ==================== ROUTES ====================
@app.route('/api/ai/health', methods=['GET'])
@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'healthy',
        'barangay': BARANGAY_CONFIG['name'],
        'quiet_hours': f"{BARANGAY_CONFIG['quiet_hours_start']}:00 - {BARANGAY_CONFIG['quiet_hours_end']}:00",
        'timestamp': datetime.now().isoformat()
    })

@app.route('/api/ai/analyze', methods=['POST'])
@app.route('/analyze', methods=['POST'])
def analyze_endpoint():
    start_time = time.time()
    temp_files = []
    
    try:
        if 'audio' not in request.files:
            return jsonify({'success': False, 'error': 'No audio file'}), 400
        
        audio_file = request.files['audio']
        logger.info(f"📁 Received file: {audio_file.filename}")
        
        temp_path = os.path.join(tempfile.gettempdir(), secure_filename(f"audio_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{audio_file.filename}"))
        audio_file.save(temp_path)
        temp_files.append(temp_path)
        
        result = analyze_audio(temp_path, 0)
        result['processing_time'] = round(time.time() - start_time, 2)
        
        # Log the response summary
        logger.info(f"📤 Response: Reportable={result.get('is_reportable')}, Severity={result.get('severity_name')}, Noise Level={result.get('noise_level', {}).get('level')}")
        
        return jsonify(result)
    except Exception as e:
        logger.error(f"❌ Analysis endpoint error: {e}")
        logger.error(traceback.format_exc())
        return jsonify({'success': False, 'error': str(e)}), 500
    finally:
        for temp_path in temp_files:
            try:
                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)
            except:
                pass

if __name__ == '__main__':
    print("\n" + "=" * 70)
    print("🏛️ BARANGAY SINTRA SIGNAL - COMPLETE NOISE MONITORING SYSTEM")
    print("=" * 70)
    print(f"📍 Barangay: {BARANGAY_CONFIG['name']}")
    print(f"🔊 Daytime Limit at 10m: {BARANGAY_CONFIG['residential_daytime_db_at_10m']} dB")
    print(f"🔇 Nighttime Limit at 10m: {BARANGAY_CONFIG['residential_nighttime_db_at_10m']} dB")
    print(f"⏰ Quiet Hours: {BARANGAY_CONFIG['quiet_hours_start']}:00 - {BARANGAY_CONFIG['quiet_hours_end']}:00")
    print(f"📏 Standard Distance: {BARANGAY_CONFIG['standard_distance']} meters")
    print(f"🎯 Speech >30s during rest hours = REPORTABLE")
    print(f"🎯 Persistent speech >60s = HIGH severity")
    print("=" * 70)
    print("✅ YAMNet loaded successfully")
    print(f"✅ Loaded {len(yamnet_classes)} YAMNet classes")
    print(f"✅ ML Model loaded: {ml_model is not None}")
    print("=" * 70)
    print("🚀 Server running on http://0.0.0.0:5001")
    print("📡 Endpoints:")
    print("   POST /api/ai/analyze  - Audio analysis")
    print("   GET  /api/ai/health   - Health check")
    print("=" * 70)
    
    app.run(host='0.0.0.0', port=5001, debug=True, threaded=True)