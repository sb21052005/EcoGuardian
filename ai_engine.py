import face_recognition
import cv2
import numpy as np
import os

# --- SAFE IMPORT BLOCK ---
TF_AVAILABLE = False
MobileNetV2 = None
decode_predictions = None

try:
    import tensorflow as tf
    from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, decode_predictions
    TF_AVAILABLE = True
    print("✅ TensorFlow imports successful.")
except Exception as e1:
    print(f"⚠️ Standard TensorFlow import failed: {e1}")
    try:
        import keras
        from keras.applications.mobilenet_v2 import MobileNetV2, decode_predictions
        TF_AVAILABLE = True
        print("✅ Standalone Keras import successful.")
    except Exception as e2:
        print(f"❌ CRITICAL: AI Model could not be loaded. Waste detection disabled.")
        TF_AVAILABLE = False

class AIEngine:
    def __init__(self):
        print("Initializing AI Engine...")
        self.waste_model = None
        
        if TF_AVAILABLE:
            try:
                self.waste_model = MobileNetV2(weights='imagenet')
                print("✅ AI Waste Model Loaded.")
            except Exception as e:
                print(f"❌ Error loading model weights: {e}")
                self.waste_model = None
        else:
            print("⚠️ Running in FACE-ONLY mode (Waste AI disabled).")

    def manual_preprocess(self, image):
        image = image.astype(np.float32)
        image /= 127.5
        image -= 1.0
        return image

    def encode_face(self, frame):
        if frame is None or frame.size == 0: return None
        try:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        except Exception: return None
        try:
            boxes = face_recognition.face_locations(rgb_frame)
            if not boxes: return None
            encodings = face_recognition.face_encodings(rgb_frame, boxes)
            if encodings: return encodings[0] 
        except Exception as e:
            print(f"Face encoding error: {e}")
            return None
        return None

    def recognize_user(self, frame, db_users):
        current_encoding = self.encode_face(frame)
        if current_encoding is None: return None
        if not db_users: return None
        known_encodings = [np.array(u['encoding']) for u in db_users]
        known_ids = [u['user_id'] for u in db_users]
        try:
            matches = face_recognition.compare_faces(known_encodings, current_encoding, tolerance=0.5)
            if True in matches:
                first_match_index = matches.index(True)
                return known_ids[first_match_index]
        except Exception: pass
        return None

    def detect_waste_type(self, frame):
        """Classifies object as PAPER, PLASTIC, or OTHER."""
        
        # --- 1. COLOR FALLBACK (If AI is broken or for strict demo control) ---
        if not self.waste_model:
            print("⚠️ AI not loaded. Using Enhanced Color Logic.")
            try:
                hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                # Saturation (Colorfulness): 0 = Black/White, 255 = Full Color
                saturation = hsv[:, :, 1].mean()
                # Brightness (Lightness): 0 = Black, 255 = White
                brightness = hsv[:, :, 2].mean()
                
                print(f"DEBUG: Sat={saturation:.1f}, Bri={brightness:.1f}")
                
                # LOGIC UPDATED FOR WHITE PAPER: 
                # Paper is usually white (Low Saturation, High Brightness)
                # We relax the thresholds to catch grey/yellowish paper
                
                # Saturation < 60 (Allows for some warm indoor lighting yellow tint)
                # Brightness > 60 (Allows for shadows, doesn't have to be pure white)
                if saturation < 60 and brightness > 60:
                    print("   -> Looks White/Grey/Light: PAPER")
                    return 'PAPER'
                else:
                    print("   -> Looks Colorful/Dark: PLASTIC")
                    return 'PLASTIC'
            except:
                return 'PLASTIC' 

        # --- 2. AI DETECTION (If AI is loaded) ---
        if frame is None or frame.shape[0] < 10 or frame.shape[1] < 10:
            return 'OTHER'

        try:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb_frame, (224, 224))
            img_array = np.expand_dims(resized, axis=0)
            img_array = self.manual_preprocess(img_array)

            preds = self.waste_model.predict(img_array)
            decoded = decode_predictions(preds, top=5)[0]

            plastic_keywords = [
                'bottle', 'nipple', 'joystick', 'remote', 'sunglasses', 
                'syringe', 'lighter', 'bag', 'mask', 'ping-pong', 'tupperware',
                'lotion', 'sunscreen', 'perfume', 'container', 'washer', 
                'switch', 'modem', 'mouse', 'phone', 'packet', 'wrapper', 'nylon',
                'plastic', 'poly', 'vinyl', 'cap', 'lid', 'straw', 'toy', 'lego'
            ]
            
            paper_keywords = [
                'carton', 'envelope', 'menu', 'tissue', 'towel', 
                'book', 'comic', 'puzzle', 'pizza', 'cup', 
                'espresso', 'notebook', 'cardboard', 'binder', 'paper', 
                'newspaper', 'magazine', 'sheet', 'document'
            ]

            print(f"DEBUG AI Saw: {decoded[0][1]} ({decoded[0][2]:.2f})") 

            for _, label, score in decoded:
                label = label.lower()
                if score < 0.05: continue 
                
                if any(k in label for k in plastic_keywords): 
                    print("   -> Matched PLASTIC")
                    return 'PLASTIC'
                if any(k in label for k in paper_keywords): 
                    print("   -> Matched PAPER")
                    return 'PAPER'
            
            # Fallback to color check if AI is unsure
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            sat = hsv[:, :, 1].mean()
            bri = hsv[:, :, 2].mean()
            
            # Same relaxed thresholds here
            if sat < 60 and bri > 60:
                 print("   -> AI Unsure, looks like PAPER")
                 return 'PAPER'
            else:
                 print("   -> AI Unsure, looks like PLASTIC")
                 return 'PLASTIC'

        except Exception as e:
            print(f"AI Prediction Error: {e}")
            return 'OTHER'