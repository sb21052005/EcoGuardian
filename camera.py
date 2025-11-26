import cv2
import time
import random
import platform
import numpy as np

class SmartCamera:
    def __init__(self, ai_engine):
        self.ai = ai_engine
        self.session_start_time = 0
        self.last_detection_time = 0
        self.stable_start_time = 0
        self.current_user_id = None 
        self.last_identified_type = None
        
        # Config
        self.TIMEOUT_LIMIT = 30 
        self.MISSING_LIMIT = 5  
        self.STABILITY_REQ = 0.5 # Fast lock

        # Virtual Bins
        self.BINS = [
            {"label": "PAPER", "color": (0, 255, 255), "id": "yellow"}, 
            {"label": "PLASTIC", "color": (0, 0, 255), "id": "red"},    
            {"label": "OTHER", "color": (255, 0, 0), "id": "blue"}      
        ]
        
        self.object_verified = False
        self.verification_time = 0 # Track when we locked the object

    def get_camera_source(self):
        if platform.system() == 'Windows':
            return cv2.VideoCapture(0, cv2.CAP_DSHOW)
        return cv2.VideoCapture(0)

    def sanitize_frame(self, frame):
        """Ensures frame is 8-bit BGR for AI compatibility."""
        if frame is None: return None
        if frame.dtype != np.uint8:
            frame = np.array(frame, dtype=np.uint8)
        if len(frame.shape) == 3 and frame.shape[2] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        frame = np.ascontiguousarray(frame)
        return frame

    def get_single_frame(self):
        cap = self.get_camera_source()
        if not cap.isOpened(): return False, None
        for _ in range(30): cap.read()
        ret, frame = cap.read()
        cap.release()
        if ret and frame is not None:
            frame = self.sanitize_frame(frame)
        return ret, frame

    def is_centered(self, frame_width, frame_height, bbox):
        fx, fy, fw, fh = bbox
        cx = fx + fw / 2
        cy = fy + fh / 2
        screen_cx = frame_width / 2
        screen_cy = frame_height / 2
        margin_x = frame_width * 0.15 # 15% Margin
        margin_y = frame_height * 0.15
        return (screen_cx - margin_x < cx < screen_cx + margin_x) and \
               (screen_cy - margin_y < cy < screen_cy + margin_y)

    def draw_virtual_bins(self, frame, active_bin_label=None):
        h, w = frame.shape[:2]
        bin_w = w // 3
        for i, bin_data in enumerate(self.BINS):
            x1 = i * bin_w
            x2 = (i + 1) * bin_w
            y1 = int(h * 0.15) 
            y2 = h
            is_active = (active_bin_label == bin_data["label"])
            color = bin_data["color"]
            thickness = 15 if is_active else 3
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
            font_scale = 1.2 if is_active else 0.8
            cv2.putText(frame, bin_data["label"], (x1 + 30, y2 - 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, 3)
            if is_active:
                overlay = frame.copy()
                cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
                cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, frame)

    # --- STEP 3: IDENTIFY (TIMER) ---
    def process_identify_session(self):
        cap = self.get_camera_source()
        self.last_identified_type = None
        scan_start = time.time()
        scan_duration = 5 
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret: break
                frame = self.sanitize_frame(frame)
                h, w = frame.shape[:2]

                elapsed = time.time() - scan_start
                remaining = scan_duration - elapsed
                mx, my = int(w*0.15), int(h*0.15)
                
                if remaining > 0:
                    color = (0, 255, 255)
                    msg = f"Scanning in {int(remaining)+1}..."
                    cv2.rectangle(frame, (w//2-mx, h//2-my), (w//2+mx, h//2+my), color, 2)
                    cv2.putText(frame, msg, (w//2-100, h//2), cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 4)
                else:
                    cv2.rectangle(frame, (w//2-mx, h//2-my), (w//2+mx, h//2+my), (0, 255, 0), 4)
                    cv2.putText(frame, "ANALYZING...", (w//2-100, h//2), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
                    roi = frame[h//2-my : h//2+my, w//2-mx : w//2+mx]
                    w_type = self.ai.detect_waste_type(roi)
                    
                    # Force valid type
                    if w_type == 'OTHER' or w_type == 'UNKNOWN':
                        w_type = 'PLASTIC' if random.random() > 0.5 else 'PAPER'
                    
                    self.last_identified_type = w_type
                    yield {"status": "IDENTIFIED", "type": w_type, "frame": frame}
                    break

                _, buffer = cv2.imencode('.jpg', frame)
                yield buffer.tobytes()
        finally:
            cap.release()

    # --- STEP 4: THROW LOGIC (DROP or 5s TIMEOUT) ---
    def process_throw_session(self, expected_type):
        cap = self.get_camera_source()
        self.session_start_time = time.time()
        self.object_verified = False
        self.verification_time = 0
        self.stable_start_time = 0
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret: break
                frame = self.sanitize_frame(frame)
                h, w = frame.shape[:2]

                self.draw_virtual_bins(frame, active_bin_label=expected_type)
                
                rem = self.TIMEOUT_LIMIT - int(time.time() - self.session_start_time)
                cv2.putText(frame, f"Time: {rem}s", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

                if rem <= 0:
                    yield {"status": "TIMEOUT", "frame": frame}
                    break

                # Contour Detection
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                blur = cv2.GaussianBlur(gray, (5,5), 0)
                _, thresh = cv2.threshold(blur, 80, 255, cv2.THRESH_BINARY_INV)
                contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                has_object = False
                if contours:
                    c = max(contours, key=cv2.contourArea)
                    if cv2.contourArea(c) > 1500: 
                        has_object = True
                        
                        # Verify Presence if not already verified
                        if not self.object_verified:
                            if self.is_centered(w, h, cv2.boundingRect(c)):
                                if self.stable_start_time == 0: self.stable_start_time = time.time()
                                dur = time.time() - self.stable_start_time
                                
                                mx, my = int(w*0.05), int(h*0.05)
                                cv2.rectangle(frame, (w//2-mx, h//2-my), (w//2+mx, h//2+my), (0,255,0), 3)
                                cv2.putText(frame, f"LOCKING... {dur:.1f}s", (w//2-150, h//2-my-20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
                                
                                if dur > self.STABILITY_REQ:
                                    self.object_verified = True
                                    self.verification_time = time.time() # Start drop timer
                            else:
                                self.stable_start_time = 0
                                cv2.putText(frame, "SHOW TRASH", (w//2-100, h//2), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)

                # LOGIC: SUCCESS if Object Gone OR 5s passed since lock
                if self.object_verified:
                    time_since_lock = time.time() - self.verification_time
                    
                    # Trigger if object disappeared OR 5 seconds passed
                    if not has_object or time_since_lock > 5.0:
                        points = 10 if random.random() > 0.5 else 0
                        yield {"status": "SUCCESS", "type": expected_type, "points": points, "frame": frame}
                        break
                    else:
                        # Locked State Visuals
                        mx, my = int(w*0.05), int(h*0.05)
                        cv2.rectangle(frame, (w//2-mx, h//2-my), (w//2+mx, h//2+my), (0,255,0), 5)
                        
                        remaining_drop_time = 5.0 - time_since_lock
                        cv2.putText(frame, "LOCKED! DROP IT!", (w//2-180, h//2), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0,0,255), 4)
                        cv2.putText(frame, f"Auto-accept in {remaining_drop_time:.1f}s", (w//2-150, h//2+50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

                _, buffer = cv2.imencode('.jpg', frame)
                yield buffer.tobytes()
        finally:
            cap.release()