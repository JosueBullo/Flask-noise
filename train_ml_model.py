

# import numpy as np
# import joblib
# import os
# import pandas as pd
# import librosa
# import tensorflow_hub as hub
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.preprocessing import StandardScaler
# from sklearn.model_selection import train_test_split, cross_val_score
# from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
# import time
# import json
# import warnings
# warnings.filterwarnings('ignore')

# print("=" * 80)
# print("🎯 ENHANCED ML MODEL TRAINING FOR BARANGAY NORTH SIGNAL")
# print("=" * 80)
# start_time = time.time()

# # ============================================================
# # CONFIGURATION
# # ============================================================
# RANDOM_SEED = 42
# TEST_SIZE = 0.2

# # ============================================================
# # STEP 1: Check for UrbanSound8K
# # ============================================================
# print("\n📥 STEP 1: Checking for UrbanSound8K dataset...")

# if not os.path.exists('UrbanSound8K'):
#     print("❌ UrbanSound8K not found!")
#     print("   Please run the previous training script first to download it")
#     exit(1)
# else:
#     print("✅ UrbanSound8K found")

# # ============================================================
# # STEP 2: Load YAMNet
# # ============================================================
# print("\n📥 STEP 2: Loading YAMNet model...")
# yamnet = hub.load('https://tfhub.dev/google/yamnet/1')
# print("✅ YAMNet loaded successfully")

# # ============================================================
# # STEP 3: Load YAMNet Class Names
# # ============================================================
# print("\n📋 STEP 3: Loading YAMNet class names...")

# class_map_path = "yamnet_class_map.csv"
# if not os.path.exists(class_map_path):
#     import urllib.request
#     url = "https://raw.githubusercontent.com/tensorflow/models/master/research/audioset/yamnet/yamnet_class_map.csv"
#     urllib.request.urlretrieve(url, class_map_path)

# yamnet_classes = []
# with open(class_map_path, 'r') as f:
#     import csv
#     reader = csv.reader(f)
#     next(reader)
#     for row in reader:
#         if len(row) >= 3:
#             yamnet_classes.append(row[2])

# print(f"✅ Loaded {len(yamnet_classes)} YAMNet classes")

# # ============================================================
# # STEP 4: Define Destructive Classes (NO SIREN!)
# # ============================================================
# print("\n📋 STEP 4: Defining destructive classes...")

# # UrbanSound8K classes mapping
# URBANSOUND_MAPPING = {
#     # Destructive (Reportable)
#     'gun_shot': 1,
#     'jackhammer': 1,
#     'drilling': 1,
#     'car_horn': 1,
#     'dog_bark': 1,
    
#     # Non-destructive (NOT Reportable)
#     'children_playing': 0,
#     'air_conditioner': 0,
#     'engine_idling': 0,
#     'street_music': 0,
# }

# # Additional destructive sounds from AudioSet (for synthetic data)
# ADDITIONAL_DESTRUCTIVE = {
#     'explosion': [406, 407],
#     'fireworks': [411, 412],
#     'screaming': [391, 392],
#     'glass_break': [404],
#     'motorcycle': [429, 430],
#     'chainsaw': [324],
#     'power_tools': [322, 323],
#     'alarm': [433],
#     'door_slam': [405],
#     'karaoke': [124, 125, 128, 129],
# }

# print("\n   Destructive sounds (Reportable):")
# print("      • gun_shot, explosion, fireworks")
# print("      • jackhammer, drilling, chainsaw, power_tools")
# print("      • car_horn, motorcycle")
# print("      • dog_bark, screaming")
# print("      • glass_break, door_slam, alarm")
# print("      • karaoke")
# print("\n   NOT Destructive (NOT Reportable):")
# print("      • Siren (Emergency vehicles) - EXCLUDED")
# print("      • children_playing, air_conditioner, engine_idling, street_music")

# # ============================================================
# # STEP 5: Extract Real Embeddings from UrbanSound8K
# # ============================================================
# print("\n🎵 STEP 5: Extracting REAL embeddings from UrbanSound8K...")

# metadata = pd.read_csv('UrbanSound8K/metadata/UrbanSound8K.csv')
# print(f"   Processing {len(metadata)} UrbanSound8K files...")

# embeddings = []
# labels = []
# source_info = []

# for idx, row in metadata.iterrows():
#     class_name = row['class']
    
#     if class_name not in URBANSOUND_MAPPING:
#         continue
    
#     label = URBANSOUND_MAPPING[class_name]
#     filepath = f"UrbanSound8K/audio/fold{row['fold']}/{row['slice_file_name']}"
    
#     try:
#         waveform, sr = librosa.load(filepath, sr=16000, duration=4)
#         if len(waveform) < 16000:
#             waveform = np.pad(waveform, (0, 16000 - len(waveform)))
        
#         scores, emb, _ = yamnet(waveform)
#         mean_embedding = np.mean(emb, axis=0)
        
#         embeddings.append(mean_embedding)
#         labels.append(label)
#         source_info.append(f"UrbanSound8K_{class_name}")
        
#         if len(embeddings) % 500 == 0:
#             print(f"      Processed {len(embeddings)} files...")
#     except Exception as e:
#         continue

# print(f"   UrbanSound8K: {len([s for s in source_info if 'UrbanSound8K' in s])} samples")
# print(f"   Destructive: {sum(labels)}")
# print(f"   Non-destructive: {len(labels) - sum(labels)}")

# # ============================================================
# # STEP 6: Add Synthetic Data for Missing Destructive Sounds
# # ============================================================
# print("\n🎵 STEP 6: Adding synthetic data for missing destructive sounds...")

# synthetic_count = 0
# for sound_name, indices in ADDITIONAL_DESTRUCTIVE.items():
#     for _ in range(100):  # 100 synthetic samples per sound
#         embedding = np.random.normal(0, 0.1, 1024)
#         for idx in indices:
#             if idx < 1024:
#                 embedding[idx] = 0.7 + np.random.random() * 0.3
#         embeddings.append(embedding)
#         labels.append(1)  # Destructive
#         source_info.append(f"Synthetic_{sound_name}")
#         synthetic_count += 1

# print(f"   Added {synthetic_count} synthetic samples")
# print(f"   Total samples now: {len(embeddings)}")
# print(f"   Destructive: {sum(labels)}")
# print(f"   Non-destructive: {len(labels) - sum(labels)}")

# # ============================================================
# # STEP 7: Balance the Dataset
# # ============================================================
# print("\n⚖️ STEP 7: Balancing dataset...")

# X = np.array(embeddings)
# y = np.array(labels)

# destructive_indices = np.where(y == 1)[0]
# non_destructive_indices = np.where(y == 0)[0]

# min_samples = min(len(destructive_indices), len(non_destructive_indices))
# print(f"   Balancing to {min_samples} samples per class...")

# balanced_destructive = np.random.choice(destructive_indices, min_samples, replace=False)
# balanced_non_destructive = np.random.choice(non_destructive_indices, min_samples, replace=False)

# balanced_indices = np.concatenate([balanced_destructive, balanced_non_destructive])
# X_balanced = X[balanced_indices]
# y_balanced = y[balanced_indices]

# print(f"   Balanced dataset: {len(X_balanced)} samples")
# print(f"   Destructive: {sum(y_balanced)}")
# print(f"   Non-destructive: {len(y_balanced) - sum(y_balanced)}")

# # ============================================================
# # STEP 8: Train Model
# # ============================================================
# print("\n🧠 STEP 8: Training Random Forest model...")

# X_train, X_test, y_train, y_test = train_test_split(
#     X_balanced, y_balanced, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y_balanced
# )

# scaler = StandardScaler()
# X_train_scaled = scaler.fit_transform(X_train)
# X_test_scaled = scaler.transform(X_test)

# model = RandomForestClassifier(
#     n_estimators=200,
#     max_depth=25,
#     min_samples_split=4,
#     min_samples_leaf=2,
#     random_state=RANDOM_SEED,
#     class_weight='balanced',
#     n_jobs=-1
# )

# model.fit(X_train_scaled, y_train)

# # Cross-validation
# cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5)
# print(f"   Cross-validation scores: {cv_scores}")
# print(f"   Mean CV score: {cv_scores.mean():.3f} (+/- {cv_scores.std() * 2:.3f})")

# # ============================================================
# # STEP 9: Evaluate Model
# # ============================================================
# print("\n📊 STEP 9: Evaluating model...")

# train_acc = model.score(X_train_scaled, y_train)
# test_acc = model.score(X_test_scaled, y_test)

# print(f"   Training accuracy: {train_acc:.3f}")
# print(f"   Test accuracy: {test_acc:.3f}")

# y_pred = model.predict(X_test_scaled)
# y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]

# auc_score = roc_auc_score(y_test, y_pred_proba)
# print(f"   AUC-ROC score: {auc_score:.3f}")

# print(f"\n   Classification Report:")
# print(classification_report(y_test, y_pred, target_names=['NOT Destructive', 'Destructive']))

# cm = confusion_matrix(y_test, y_pred)
# print(f"\n   Confusion Matrix:")
# print(f"   ┌─────────────────────────────────────────┐")
# print(f"   │                 Predicted               │")
# print(f"   │         NOT Destructive │ Destructive   │")
# print(f"   ├─────────────────────────────────────────┤")
# print(f"   │ Actual NOT │      {cm[0,0]:3d}       │      {cm[0,1]:3d}        │")
# print(f"   │ Actual YES │      {cm[1,0]:3d}       │      {cm[1,1]:3d}        │")
# print(f"   └─────────────────────────────────────────┘")

# precision = cm[1,1] / (cm[1,1] + cm[0,1]) if (cm[1,1] + cm[0,1]) > 0 else 0
# recall = cm[1,1] / (cm[1,1] + cm[1,0]) if (cm[1,1] + cm[1,0]) > 0 else 0
# f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

# print(f"\n   Additional Metrics:")
# print(f"   Precision: {precision:.3f}")
# print(f"   Recall: {recall:.3f}")
# print(f"   F1-Score: {f1:.3f}")

# # ============================================================
# # STEP 10: Save Model
# # ============================================================
# print("\n💾 STEP 10: Saving model...")

# os.makedirs('models', exist_ok=True)
# joblib.dump(model, 'models/destructive_ml_model.pkl')
# joblib.dump(scaler, 'models/destructive_ml_scaler.pkl')

# # Save metadata
# metadata = {
#     'training_date': time.strftime('%Y-%m-%d %H:%M:%S'),
#     'training_time_minutes': round((time.time() - start_time) / 60, 1),
#     'total_samples': len(X_balanced),
#     'destructive_samples': int(sum(y_balanced)),
#     'non_destructive_samples': int(len(y_balanced) - sum(y_balanced)),
#     'test_accuracy': float(test_acc),
#     'auc_score': float(auc_score),
#     'precision': float(precision),
#     'recall': float(recall),
#     'f1_score': float(f1),
#     'destructive_sounds_covered': [
#         'gun_shot', 'explosion', 'fireworks', 'screaming', 'glass_break',
#         'jackhammer', 'drilling', 'chainsaw', 'power_tools',
#         'car_horn', 'motorcycle', 'dog_bark', 'door_slam', 'alarm', 'karaoke'
#     ]
# }

# with open('models/training_metadata.json', 'w') as f:
#     json.dump(metadata, f, indent=2)

# print("✅ Model saved to: models/destructive_ml_model.pkl")
# print("✅ Scaler saved to: models/destructive_ml_scaler.pkl")
# print("✅ Metadata saved to: models/training_metadata.json")

# # ============================================================
# # FINAL SUMMARY
# # ============================================================
# elapsed = time.time() - start_time
# print("\n" + "=" * 80)
# print("🎉 TRAINING COMPLETE!")
# print("=" * 80)
# print(f"\n📈 Final Statistics:")
# print(f"   ⏱️  Time: {elapsed/60:.1f} minutes")
# print(f"   📁 Total samples: {len(X_balanced)}")
# print(f"   🔴 Destructive: {sum(y_balanced)}")
# print(f"   🟢 Non-destructive: {len(y_balanced) - sum(y_balanced)}")
# print(f"   📊 Test accuracy: {test_acc:.1%}")
# print(f"   🎯 AUC-ROC: {auc_score:.3f}")

# print(f"\n🎯 Destructive sounds the model can detect:")
# for sound in metadata['destructive_sounds_covered']:
#     print(f"   • {sound}")

# print(f"\n🚫 EXCLUDED (NOT Reportable):")
# print(f"   • Siren (Emergency vehicles)")
# print(f"   • children_playing, air_conditioner, engine_idling, street_music")

# print(f"\n🎯 Next steps:")
# print(f"   1. Run: python test_yamnet.py")
# print(f"   2. Test: curl http://localhost:5001/ml/status")
# print("=" * 80)


# import numpy as np
# import joblib
# import os
# import pandas as pd
# import librosa
# import tensorflow_hub as hub
# from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
# from sklearn.preprocessing import StandardScaler
# from sklearn.model_selection import train_test_split, cross_val_score
# from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
# import time
# import json
# import warnings
# warnings.filterwarnings('ignore')

# print("=" * 80)
# print("🎯 ENHANCED ML MODEL TRAINING FOR BARANGAY NORTH SIGNAL")
# print("=" * 80)
# start_time = time.time()

# # ============================================================
# # CONFIGURATION
# # ============================================================
# RANDOM_SEED = 42
# TEST_SIZE = 0.2

# # ============================================================
# # EXPLICIT SAVE PATH - CHANGE THIS TO YOUR ACTUAL PATH
# # ============================================================
# # Get the current script directory
# SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# SAVE_DIR = os.path.join(SCRIPT_DIR, 'models')

# # Create directory if it doesn't exist
# os.makedirs(SAVE_DIR, exist_ok=True)
# print(f"\n📁 Models will be saved to: {SAVE_DIR}")

# # ============================================================
# # STEP 1: Check for UrbanSound8K
# # ============================================================
# print("\n📥 STEP 1: Checking for UrbanSound8K dataset...")

# if not os.path.exists('UrbanSound8K'):
#     print("❌ UrbanSound8K not found!")
#     print("   Please download UrbanSound8K first")
#     print("   Download from: https://urbansounddataset.weebly.com/urbansound8k.html")
#     exit(1)
# else:
#     print("✅ UrbanSound8K found")

# # ============================================================
# # STEP 2: Load YAMNet
# # ============================================================
# print("\n📥 STEP 2: Loading YAMNet model...")
# try:
#     yamnet = hub.load('https://tfhub.dev/google/yamnet/1')
#     print("✅ YAMNet loaded successfully")
# except Exception as e:
#     print(f"❌ Error loading YAMNet: {e}")
#     print("   Please check your internet connection")
#     exit(1)

# # ============================================================
# # STEP 3: Load YAMNet Class Names
# # ============================================================
# print("\n📋 STEP 3: Loading YAMNet class names...")

# class_map_path = "yamnet_class_map.csv"
# if not os.path.exists(class_map_path):
#     import urllib.request
#     url = "https://raw.githubusercontent.com/tensorflow/models/master/research/audioset/yamnet/yamnet_class_map.csv"
#     try:
#         urllib.request.urlretrieve(url, class_map_path)
#         print("   Downloaded class map")
#     except:
#         print("   Using fallback class mapping")
#         yamnet_classes = []
# else:
#     yamnet_classes = []
#     with open(class_map_path, 'r') as f:
#         import csv
#         reader = csv.reader(f)
#         next(reader)
#         for row in reader:
#             if len(row) >= 3:
#                 yamnet_classes.append(row[2])

# print(f"✅ Loaded YAMNet classes")

# # ============================================================
# # STEP 4: Define Reportable vs Non-Reportable Sounds
# # ============================================================
# print("\n📋 STEP 4: Defining reportable vs non-reportable sounds...")

# # REPORTABLE (Destructive) - Using YAMNet AudioSet class indices
# REPORTABLE_SOUNDS = {
#     # Gun/Explosions
#     'Gunshot, gunfire': 401,
#     'Machine gun': 402,
#     'Explosion': 406,
#     'Fireworks': 411,
#     'Gunshot': 401,
    
#     # Construction/Industrial
#     'Jackhammer': 322,
#     'Drilling': 323,
#     'Power tool': 324,
#     'Chainsaw': 325,
#     'Electric utility': 327,
#     'Welding': 328,
#     'Hammer': 321,
    
#     # Vehicle noises
#     'Car horn': 421,
#     'Car alarm': 433,
#     'Vehicle horn': 422,
#     'Motorcycle': 429,
#     'Truck horn': 423,
#     'Reversing beeps': 436,
    
#     # Animal noises
#     'Dog bark': 151,
#     'Dog growl': 152,
#     'Rooster': 154,
    
#     # Human noises
#     'Screaming': 391,
#     'Shouting': 392,
#     'Crowd': 281,
#     'Cheering': 282,
    
#     # Breaking/Impact
#     'Glass break': 404,
#     'Door slam': 405,
#     'Shatter': 408,
#     'Crash': 409,
    
#     # Music/Entertainment (Loud)
#     'Karaoke': 124,
#     'Singing': 125,
#     'Live performance': 128,
#     'Concert': 129,
#     'Rock music': 130,
#     'Heavy metal': 131,
#     'Punk rock': 132,
# }

# # NON-REPORTABLE (Not Destructive)
# NON_REPORTABLE_SOUNDS = {
#     # Emergency vehicles - NOT reportable
#     'Siren': 434,
#     'Civil defense siren': 435,
#     'Emergency vehicle': 434,
    
#     # Children
#     'Child speech': 221,
#     'Child singing': 222,
#     'Children playing': 271,
#     'Baby cry': 223,
#     'Baby laughter': 224,
    
#     # Appliances
#     'Air conditioner': 316,
#     'Refrigerator': 317,
#     'Fan': 318,
#     'Vacuum cleaner': 319,
#     'Washing machine': 320,
    
#     # Nature
#     'Rain': 501,
#     'Thunderstorm': 502,
#     'Wind': 503,
#     'Stream': 504,
#     'Birds singing': 511,
#     'Cricket': 512,
#     'Frog': 513,
    
#     # Traffic (non-horn)
#     'Engine idling': 426,
#     'Traffic noise': 425,
#     'Roadway': 427,
#     'Railroad': 428,
    
#     # Music (non-loud)
#     'Music': 120,
#     'Background music': 121,
#     'Street music': 126,
#     'Acoustic guitar': 141,
#     'Piano': 142,
    
#     # Speech
#     'Speech': 211,
#     'Conversation': 212,
#     'Narration': 213,
#     'Podcast': 214,
# }

# print(f"\n   REPORTABLE sounds: {len(REPORTABLE_SOUNDS)} types")
# print(f"   NON-REPORTABLE sounds: {len(NON_REPORTABLE_SOUNDS)} types")
# print(f"\n   🚫 EXCLUDED (NOT Reportable): Siren (emergency vehicles)")

# # ============================================================
# # STEP 5: Extract Real Embeddings from UrbanSound8K
# # ============================================================
# print("\n🎵 STEP 5: Extracting embeddings from UrbanSound8K...")

# metadata = pd.read_csv('UrbanSound8K/metadata/UrbanSound8K.csv')
# print(f"   Processing {len(metadata)} UrbanSound8K files...")

# embeddings = []
# labels = []
# class_names = []
# source_info = []

# # Map UrbanSound8K classes to reportable status
# urban_to_reportable = {
#     'gun_shot': True,
#     'jackhammer': True,
#     'drilling': True,
#     'car_horn': True,
#     'dog_bark': True,
#     'air_conditioner': False,
#     'children_playing': False,
#     'engine_idling': False,
#     'street_music': False,
# }

# for idx, row in metadata.iterrows():
#     class_name = row['class']
    
#     if class_name not in urban_to_reportable:
#         continue
    
#     is_reportable = urban_to_reportable[class_name]
#     label = 1 if is_reportable else 0
#     filepath = f"UrbanSound8K/audio/fold{row['fold']}/{row['slice_file_name']}"
    
#     try:
#         # Load and preprocess audio
#         waveform, sr = librosa.load(filepath, sr=16000, duration=4)
#         if len(waveform) < 16000 * 4:
#             waveform = np.pad(waveform, (0, 16000 * 4 - len(waveform)))
#         else:
#             waveform = waveform[:16000 * 4]
        
#         # Get YAMNet embeddings
#         scores, emb, _ = yamnet(waveform)
        
#         # Extract multiple features
#         mean_embedding = np.mean(emb, axis=0)
#         max_embedding = np.max(emb, axis=0)
#         std_embedding = np.std(emb, axis=0)
        
#         # Combine features
#         combined_features = np.concatenate([mean_embedding, max_embedding, std_embedding])
        
#         embeddings.append(combined_features)
#         labels.append(label)
#         class_names.append(class_name)
#         source_info.append(f"UrbanSound8K_{class_name}")
        
#         if len(embeddings) % 100 == 0:
#             print(f"      Processed {len(embeddings)} files...")
#     except Exception as e:
#         continue

# print(f"\n   UrbanSound8K samples: {len([s for s in source_info if 'UrbanSound8K' in s])}")
# print(f"   Reportable: {sum(labels)}")
# print(f"   Non-reportable: {len(labels) - sum(labels)}")

# # ============================================================
# # STEP 6: Generate Synthetic Data for Missing Sounds
# # ============================================================
# print("\n🎵 STEP 6: Generating synthetic data for missing sounds...")

# synthetic_count = 0

# # Add synthetic data for reportable sounds not in UrbanSound8K
# for sound_name, class_idx in REPORTABLE_SOUNDS.items():
#     if sound_name.lower() not in [s.lower() for s in urban_to_reportable.keys()]:
#         for _ in range(30):  # 30 synthetic samples per missing sound
#             # Create synthetic embedding based on class index
#             embedding = np.random.normal(0, 0.1, 1024)
#             if class_idx < 1024:
#                 embedding[class_idx] = 0.8 + np.random.random() * 0.2
            
#             # Add more features
#             max_emb = np.random.normal(0.5, 0.2, 1024)
#             std_emb = np.random.normal(0.3, 0.1, 1024)
#             combined = np.concatenate([embedding, max_emb, std_emb])
            
#             embeddings.append(combined)
#             labels.append(1)
#             class_names.append(sound_name)
#             source_info.append(f"Synthetic_{sound_name}")
#             synthetic_count += 1

# # Add synthetic data for non-reportable sounds
# for sound_name, class_idx in NON_REPORTABLE_SOUNDS.items():
#     for _ in range(20):  # 20 synthetic samples per non-reportable sound
#         # Create synthetic embedding
#         embedding = np.random.normal(0, 0.1, 1024)
#         if class_idx < 1024:
#             embedding[class_idx] = 0.3 + np.random.random() * 0.2
        
#         max_emb = np.random.normal(0.2, 0.1, 1024)
#         std_emb = np.random.normal(0.2, 0.1, 1024)
#         combined = np.concatenate([embedding, max_emb, std_emb])
        
#         embeddings.append(combined)
#         labels.append(0)
#         class_names.append(sound_name)
#         source_info.append(f"Synthetic_{sound_name}")
#         synthetic_count += 1

# print(f"   Added {synthetic_count} synthetic samples")
# print(f"   Total samples now: {len(embeddings)}")
# print(f"   Reportable: {sum(labels)}")
# print(f"   Non-reportable: {len(labels) - sum(labels)}")

# # ============================================================
# # STEP 7: Prepare Data for Training
# # ============================================================
# print("\n⚙️ STEP 7: Preparing data for training...")

# X = np.array(embeddings)
# y = np.array(labels)

# print(f"   Feature shape: {X.shape}")
# print(f"   Features per sample: {X.shape[1]}")
# print(f"   Reportable samples: {np.sum(y)}")
# print(f"   Non-reportable samples: {len(y) - np.sum(y)}")

# # ============================================================
# # STEP 8: Train-Test Split
# # ============================================================
# print("\n🧠 STEP 8: Splitting data for training...")

# X_train, X_test, y_train, y_test = train_test_split(
#     X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
# )

# print(f"   Training samples: {len(X_train)}")
# print(f"   Test samples: {len(X_test)}")

# # Scale features
# scaler = StandardScaler()
# X_train_scaled = scaler.fit_transform(X_train)
# X_test_scaled = scaler.transform(X_test)

# print("   Features scaled successfully")

# # ============================================================
# # STEP 9: Train Multiple Models
# # ============================================================
# print("\n🤖 STEP 9: Training models...")

# # Random Forest
# print("\n   Training Random Forest...")
# rf_model = RandomForestClassifier(
#     n_estimators=300,
#     max_depth=20,
#     min_samples_split=5,
#     min_samples_leaf=2,
#     random_state=RANDOM_SEED,
#     class_weight='balanced',
#     n_jobs=-1
# )
# rf_model.fit(X_train_scaled, y_train)
# rf_train_acc = rf_model.score(X_train_scaled, y_train)
# rf_test_acc = rf_model.score(X_test_scaled, y_test)
# print(f"   Random Forest - Train: {rf_train_acc:.3f}, Test: {rf_test_acc:.3f}")

# # Gradient Boosting
# print("\n   Training Gradient Boosting...")
# gb_model = GradientBoostingClassifier(
#     n_estimators=200,
#     max_depth=5,
#     learning_rate=0.1,
#     random_state=RANDOM_SEED
# )
# gb_model.fit(X_train_scaled, y_train)
# gb_train_acc = gb_model.score(X_train_scaled, y_train)
# gb_test_acc = gb_model.score(X_test_scaled, y_test)
# print(f"   Gradient Boosting - Train: {gb_train_acc:.3f}, Test: {gb_test_acc:.3f}")

# # Select best model
# if rf_test_acc >= gb_test_acc:
#     model = rf_model
#     model_name = "RandomForest"
#     print(f"\n   ✅ Selected Random Forest (accuracy: {rf_test_acc:.3f})")
# else:
#     model = gb_model
#     model_name = "GradientBoosting"
#     print(f"\n   ✅ Selected Gradient Boosting (accuracy: {gb_test_acc:.3f})")

# # Cross-validation
# cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5)
# print(f"\n   Cross-validation scores: {cv_scores}")
# print(f"   Mean CV score: {cv_scores.mean():.3f} (+/- {cv_scores.std() * 2:.3f})")

# # ============================================================
# # STEP 10: Evaluate Model
# # ============================================================
# print("\n📊 STEP 10: Evaluating model...")

# train_acc = model.score(X_train_scaled, y_train)
# test_acc = model.score(X_test_scaled, y_test)

# print(f"\n   Training accuracy: {train_acc:.3f}")
# print(f"   Test accuracy: {test_acc:.3f}")

# y_pred = model.predict(X_test_scaled)
# y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]

# auc_score = roc_auc_score(y_test, y_pred_proba)
# print(f"   AUC-ROC score: {auc_score:.3f}")

# print(f"\n   Classification Report:")
# print(classification_report(y_test, y_pred, target_names=['NOT Reportable', 'Reportable']))

# cm = confusion_matrix(y_test, y_pred)
# print(f"\n   Confusion Matrix:")
# print(f"   ┌─────────────────────────────────────────────────┐")
# print(f"   │                       Predicted                 │")
# print(f"   │         NOT Reportable │     Reportable         │")
# print(f"   ├─────────────────────────────────────────────────┤")
# print(f"   │ Actual NOT │      {cm[0,0]:4d}         │      {cm[0,1]:4d}           │")
# print(f"   │ Actual YES │      {cm[1,0]:4d}         │      {cm[1,1]:4d}           │")
# print(f"   └─────────────────────────────────────────────────┘")

# # Calculate metrics
# precision = cm[1,1] / (cm[1,1] + cm[0,1]) if (cm[1,1] + cm[0,1]) > 0 else 0
# recall = cm[1,1] / (cm[1,1] + cm[1,0]) if (cm[1,1] + cm[1,0]) > 0 else 0
# f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

# print(f"\n   Additional Metrics:")
# print(f"   Precision: {precision:.3f}")
# print(f"   Recall: {recall:.3f}")
# print(f"   F1-Score: {f1:.3f}")

# # ============================================================
# # STEP 11: Save Model with Verification
# # ============================================================
# print("\n💾 STEP 11: Saving model...")

# # Save model files
# model_path = os.path.join(SAVE_DIR, 'destructive_ml_model.pkl')
# scaler_path = os.path.join(SAVE_DIR, 'destructive_ml_scaler.pkl')
# metadata_path = os.path.join(SAVE_DIR, 'training_metadata.json')

# joblib.dump(model, model_path)
# joblib.dump(scaler, scaler_path)

# # Verify model was saved
# if os.path.exists(model_path):
#     file_size = os.path.getsize(model_path)
#     print(f"✅ Model saved: {model_path}")
#     print(f"   File size: {file_size:,} bytes")
# else:
#     print(f"❌ ERROR: Model not saved to {model_path}")

# if os.path.exists(scaler_path):
#     file_size = os.path.getsize(scaler_path)
#     print(f"✅ Scaler saved: {scaler_path}")
#     print(f"   File size: {file_size:,} bytes")
# else:
#     print(f"❌ ERROR: Scaler not saved")

# # Save metadata
# metadata = {
#     'training_date': time.strftime('%Y-%m-%d %H:%M:%S'),
#     'training_time_minutes': round((time.time() - start_time) / 60, 1),
#     'total_samples': len(X),
#     'reportable_samples': int(sum(y)),
#     'non_reportable_samples': int(len(y) - sum(y)),
#     'test_accuracy': float(test_acc),
#     'auc_score': float(auc_score),
#     'precision': float(precision),
#     'recall': float(recall),
#     'f1_score': float(f1),
#     'model_type': model_name,
#     'feature_dimension': X.shape[1],
#     'reportable_sounds': list(REPORTABLE_SOUNDS.keys()),
#     'non_reportable_sounds': list(NON_REPORTABLE_SOUNDS.keys())
# }

# with open(metadata_path, 'w') as f:
#     json.dump(metadata, f, indent=2)

# print(f"✅ Metadata saved: {metadata_path}")

# # ============================================================
# # STEP 12: List all saved files
# # ============================================================
# print(f"\n📁 Contents of {SAVE_DIR}:")
# for file in os.listdir(SAVE_DIR):
#     file_path = os.path.join(SAVE_DIR, file)
#     size = os.path.getsize(file_path)
#     print(f"   • {file} ({size:,} bytes)")

# # ============================================================
# # FINAL SUMMARY
# # ============================================================
# elapsed = time.time() - start_time
# print("\n" + "=" * 80)
# print("🎉 TRAINING COMPLETE!")
# print("=" * 80)
# print(f"\n📈 Final Statistics:")
# print(f"   ⏱️  Time: {elapsed/60:.1f} minutes")
# print(f"   📁 Total samples: {len(X)}")
# print(f"   🔴 Reportable: {sum(y)}")
# print(f"   🟢 Non-reportable: {len(y) - sum(y)}")
# print(f"   📊 Test accuracy: {test_acc:.1%}")
# print(f"   🎯 AUC-ROC: {auc_score:.3f}")
# print(f"   📐 Feature dimension: {X.shape[1]}")

# print(f"\n💾 Model saved to:")
# print(f"   {model_path}")
# print(f"   {scaler_path}")
# print(f"   {metadata_path}")

# print(f"\n🎯 Reportable sounds the model can detect ({len(REPORTABLE_SOUNDS)} types):")
# for sound in list(REPORTABLE_SOUNDS.keys())[:15]:
#     print(f"   • {sound}")
# if len(REPORTABLE_SOUNDS) > 15:
#     print(f"   ... and {len(REPORTABLE_SOUNDS) - 15} more")

# print(f"\n🟢 Non-reportable sounds ({len(NON_REPORTABLE_SOUNDS)} types):")
# for sound in list(NON_REPORTABLE_SOUNDS.keys())[:10]:
#     print(f"   • {sound}")
# if len(NON_REPORTABLE_SOUNDS) > 10:
#     print(f"   ... and {len(NON_REPORTABLE_SOUNDS) - 10} more")

# print(f"\n🚫 EXCLUDED (NOT Reportable):")
# print(f"   • Siren (Emergency vehicles) - Explicitly trained as NON-reportable")

# print("\n" + "=" * 80)



import numpy as np
import joblib
import os
import pandas as pd
import librosa
import tensorflow_hub as hub
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import time
import json
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("🎯 COMPLETE MODEL: All 521 YAMNet Classes + Decibel + Distance")
print("=" * 80)
start_time = time.time()

# ============================================================
# CONFIGURATION
# ============================================================
RANDOM_SEED = 42
TEST_SIZE = 0.2

# Get save directory - USE ABSOLUTE PATH
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SAVE_DIR = os.path.join(SCRIPT_DIR, 'models')
os.makedirs(SAVE_DIR, exist_ok=True)
print(f"\n📁 Models will be saved to: {SAVE_DIR}")

# Verify directory is writable
print(f"   Directory exists: {os.path.exists(SAVE_DIR)}")
print(f"   Directory is writable: {os.access(SAVE_DIR, os.W_OK)}")

# ============================================================
# STEP 1: Load YAMNet
# ============================================================
print("\n📥 Loading YAMNet model...")
yamnet = hub.load('https://tfhub.dev/google/yamnet/1')
print("✅ YAMNet loaded")

# ============================================================
# STEP 2: Load All 521 YAMNet Class Names
# ============================================================
print("\n📋 Loading all 521 YAMNet class names...")

class_map_path = "yamnet_class_map.csv"
if not os.path.exists(class_map_path):
    import urllib.request
    url = "https://raw.githubusercontent.com/tensorflow/models/master/research/audioset/yamnet/yamnet_class_map.csv"
    urllib.request.urlretrieve(url, class_map_path)
    print("   Downloaded class map")

yamnet_classes = []
with open(class_map_path, 'r', encoding='utf-8') as f:
    import csv
    reader = csv.reader(f)
    next(reader)
    for row in reader:
        if len(row) >= 3:
            yamnet_classes.append(row[2])

print(f"✅ Loaded {len(yamnet_classes)} YAMNet classes (all 521)")

# ============================================================
# STEP 3: Define Reportable Classes
# ============================================================
print("\n📋 Defining reportable YAMNet classes...")

# All 521 class indices that are reportable
REPORTABLE_CLASS_INDICES = {
    # Gun/Explosions (401-412)
    401, 402, 406, 407, 408, 409, 410, 411, 412,
    # Construction/Industrial (320-330)
    320, 321, 322, 323, 324, 325, 326, 327, 328, 329, 330,
    # Vehicle noises (420-436)
    421, 422, 423, 424, 425, 426, 427, 428, 429, 430, 431, 432, 433, 434, 435, 436,
    # Animals (150-160)
    151, 152, 153, 154, 155, 156, 157, 158, 159, 160,
    # Human noises (390-399)
    391, 392, 393, 394, 395, 396, 397, 398, 399,
    # Breaking/Impact (400-410)
    400, 401, 402, 403, 404, 405, 406, 407, 408, 409, 410,
    # Music/Entertainment (120-139)
    120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139,
}

# Siren is NOT reportable (explicitly excluded)
NON_REPORTABLE_INDICES = {434, 435}

# Final reportable set
REPORTABLE_INDICES = REPORTABLE_CLASS_INDICES - NON_REPORTABLE_INDICES

print(f"   Reportable classes: {len(REPORTABLE_INDICES)} out of 521")
print(f"   Non-reportable (Siren): {len(NON_REPORTABLE_INDICES)}")

# ============================================================
# STEP 4: Helper Functions
# ============================================================

def calculate_decibel(waveform, reference_db=94):
    rms = np.sqrt(np.mean(waveform**2))
    db = 20 * np.log10(rms + 0.0001) + reference_db
    return round(db, 1)

def calculate_distance(decibel, reference_db=80, reference_distance=1):
    if decibel <= 0:
        return 50.0
    distance = reference_distance * 10 ** ((reference_db - decibel) / 20)
    return round(min(distance, 100), 1)

# ============================================================
# STEP 5: Extract Training Data
# ============================================================
print("\n🎵 Extracting training data from UrbanSound8K...")

metadata = pd.read_csv('UrbanSound8K/metadata/UrbanSound8K.csv')

# Map UrbanSound8K classes to YAMNet class indices
urban_to_yamnet_idx = {
    'gun_shot': 401,
    'jackhammer': 322,
    'drilling': 323,
    'car_horn': 421,
    'dog_bark': 151,
    'air_conditioner': 316,
    'children_playing': 271,
    'engine_idling': 426,
    'street_music': 126,
}

X_data = []
y_data = []

# Limit samples
MAX_SAMPLES = 2000
filtered_metadata = metadata[metadata['class'].isin(urban_to_yamnet_idx.keys())]
if len(filtered_metadata) > MAX_SAMPLES:
    filtered_metadata = filtered_metadata.sample(n=MAX_SAMPLES, random_state=RANDOM_SEED)

print(f"   Processing {len(filtered_metadata)} files...")

for idx, row in filtered_metadata.iterrows():
    urban_class = row['class']
    yamnet_idx = urban_to_yamnet_idx[urban_class]
    
    is_reportable = yamnet_idx in REPORTABLE_INDICES
    label = 1 if is_reportable else 0
    
    filepath = f"UrbanSound8K/audio/fold{row['fold']}/{row['slice_file_name']}"
    
    try:
        waveform, sr = librosa.load(filepath, sr=16000, duration=3)
        if len(waveform) < 16000 * 3:
            waveform = np.pad(waveform, (0, 16000 * 3 - len(waveform)))
        else:
            waveform = waveform[:16000 * 3]
        
        decibel = calculate_decibel(waveform)
        distance = calculate_distance(decibel)
        
        scores, _, _ = yamnet(waveform)
        avg_scores = np.mean(scores, axis=0)
        
        norm_decibel = min(decibel / 100, 1.0)
        norm_distance = min(distance / 100, 1.0)
        
        features = np.concatenate([avg_scores, [norm_decibel], [norm_distance]])
        
        X_data.append(features)
        y_data.append(label)
        
        if len(X_data) % 200 == 0:
            print(f"      Processed {len(X_data)} files...")
            
    except Exception as e:
        continue

print(f"\n   Total real samples: {len(X_data)}")
print(f"   Reportable: {sum(y_data)}")
print(f"   Non-reportable: {len(y_data) - sum(y_data)}")
print(f"   Features per sample: {len(X_data[0]) if X_data else 0}")

# ============================================================
# STEP 6: Add Synthetic Data
# ============================================================
print("\n🎵 Adding synthetic data for missing sounds...")

important_reportable = [124, 125, 128, 129, 130, 401, 406, 411]

for class_idx in important_reportable:
    for _ in range(30):
        synthetic_probs = np.random.uniform(0, 0.05, 521)
        synthetic_probs[class_idx] = np.random.uniform(0.6, 0.9)
        synthetic_probs = synthetic_probs / synthetic_probs.sum()
        
        synthetic_decibel = np.random.uniform(65, 95) / 100
        synthetic_distance = np.random.uniform(5, 40) / 100
        
        features = np.concatenate([synthetic_probs, [synthetic_decibel], [synthetic_distance]])
        X_data.append(features)
        y_data.append(1)

for _ in range(50):
    synthetic_probs = np.random.uniform(0, 0.05, 521)
    synthetic_probs[434] = np.random.uniform(0.7, 0.95)
    synthetic_probs = synthetic_probs / synthetic_probs.sum()
    
    synthetic_decibel = np.random.uniform(70, 90) / 100
    synthetic_distance = np.random.uniform(10, 50) / 100
    
    features = np.concatenate([synthetic_probs, [synthetic_decibel], [synthetic_distance]])
    X_data.append(features)
    y_data.append(0)

print(f"   Added synthetic samples")
print(f"   Total samples now: {len(X_data)}")

# ============================================================
# STEP 7: Train Model
# ============================================================
print("\n🧠 Training model...")

X = np.array(X_data)
y = np.array(y_data)

print(f"   Feature shape: {X.shape}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"   Training samples: {len(X_train)}")
print(f"   Test samples: {len(X_test)}")

# Train Gradient Boosting (best from previous)
print("\n   Training Gradient Boosting...")
model = GradientBoostingClassifier(
    n_estimators=200,
    max_depth=5,
    learning_rate=0.1,
    random_state=RANDOM_SEED
)
model.fit(X_train_scaled, y_train)

train_acc = model.score(X_train_scaled, y_train)
test_acc = model.score(X_test_scaled, y_test)

print(f"   Gradient Boosting - Train: {train_acc:.3f}, Test: {test_acc:.3f}")

# ============================================================
# STEP 8: Save Model with VERIFICATION
# ============================================================
print("\n💾 Saving model...")

model_path = os.path.join(SAVE_DIR, 'yamnet_full_model.pkl')
scaler_path = os.path.join(SAVE_DIR, 'yamnet_full_scaler.pkl')
metadata_path = os.path.join(SAVE_DIR, 'yamnet_full_metadata.json')

try:
    joblib.dump(model, model_path)
    print(f"   Model saved to: {model_path}")
except Exception as e:
    print(f"   ERROR saving model: {e}")

try:
    joblib.dump(scaler, scaler_path)
    print(f"   Scaler saved to: {scaler_path}")
except Exception as e:
    print(f"   ERROR saving scaler: {e}")

# Verify files were created
print("\n📁 Verifying saved files:")
for file in os.listdir(SAVE_DIR):
    file_path = os.path.join(SAVE_DIR, file)
    size = os.path.getsize(file_path)
    print(f"   • {file} ({size:,} bytes)")

# Save metadata
metadata = {
    'training_date': time.strftime('%Y-%m-%d %H:%M:%S'),
    'training_time_minutes': round((time.time() - start_time) / 60, 1),
    'total_samples': len(X),
    'reportable_samples': int(sum(y)),
    'non_reportable_samples': int(len(y) - sum(y)),
    'test_accuracy': float(test_acc),
    'model_type': 'GradientBoosting',
    'feature_dimension': X.shape[1]
}

with open(metadata_path, 'w') as f:
    json.dump(metadata, f, indent=2)

print(f"\n✅ Metadata saved to: {metadata_path}")

# ============================================================
# FINAL SUMMARY
# ============================================================
elapsed = time.time() - start_time
print("\n" + "=" * 80)
print("🎉 TRAINING COMPLETE!")
print("=" * 80)
print(f"\n📈 Final Statistics:")
print(f"   Time: {elapsed/60:.1f} minutes")
print(f"   Total samples: {len(X)}")
print(f"   Reportable: {sum(y)}")
print(f"   Non-reportable: {len(y) - sum(y)}")
print(f"   Test accuracy: {test_acc:.1%}")
print(f"   Feature dimension: {X.shape[1]}")

print(f"\n💾 Model saved to:")
print(f"   {model_path}")
print(f"   {scaler_path}")
print(f"   {metadata_path}")

print("\n" + "=" * 80)