from flask import Flask, Response, jsonify, request
import mysql.connector
import json
import cv2
import sys
from camera import SmartCamera
from ai_engine import AIEngine

app = Flask(__name__)

# --- CONFIGURATION ---
db_config = {
    'user': 'root',
    'password': '123456789!!!', # <--- UPDATE THIS
    'host': 'localhost',
    'database': 'smart_bin_db'
}

def add_cors_headers(response):
    response.headers['Access-Control-Allow-Origin'] = '*'
    response.headers['Access-Control-Allow-Headers'] = 'Content-Type'
    response.headers['Access-Control-Allow-Methods'] = 'POST, OPTIONS, GET'
    return response

@app.after_request
def after_request(response): return add_cors_headers(response)

print("System Starting...")
try:
    ai = AIEngine()
    cam = SmartCamera(ai)
except Exception as e:
    print(f"CRITICAL STARTUP ERROR: {e}")
    sys.exit(1)

def get_db_connection(): return mysql.connector.connect(**db_config)

@app.route('/register_face', methods=['POST', 'OPTIONS'])
def register():
    if request.method == 'OPTIONS': return jsonify({}), 200
    try:
        ret, frame = cam.get_single_frame()
        if not ret: return jsonify({"status": "error", "message": "Camera failed."}), 500
        encoding = ai.encode_face(frame)
        if encoding is None: return jsonify({"status": "error", "message": "No face detected."}), 400
        name = request.json.get('name', 'Unknown')
        encoding_json = json.dumps(encoding.tolist())
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("INSERT INTO users (name, face_encoding) VALUES (%s, %s)", (name, encoding_json))
        conn.commit()
        uid = cursor.lastrowid
        conn.close()
        return jsonify({"status": "success", "user_id": uid})
    except Exception as e: return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/login', methods=['POST', 'OPTIONS'])
def login():
    if request.method == 'OPTIONS': return jsonify({}), 200
    try:
        ret, frame = cam.get_single_frame()
        if not ret: return jsonify({"status": "error", "message": "Camera failed."}), 500
        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT user_id, face_encoding, name FROM users")
        users = []
        for u in cursor.fetchall():
            if u['face_encoding']:
                try:
                    enc = u['face_encoding']
                    if isinstance(enc, bytes): enc = enc.decode('utf-8')
                    u['encoding'] = json.loads(enc)
                    users.append(u)
                except: pass
        conn.close()
        user_id = ai.recognize_user(frame, users)
        if user_id:
            cam.current_user_id = user_id
            return jsonify({"status": "success", "user_id": user_id})
        return jsonify({"status": "failed", "message": "Face not recognized"}), 401
    except Exception as e: return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/identify_feed')
def identify_feed():
    def generate():
        for item in cam.process_identify_session():
            if isinstance(item, dict):
                # If we get a result dict, show final frame and stop
                if item['status'] == 'IDENTIFIED':
                    frame = item['frame']
                    cv2.putText(frame, f"DETECTED: {item['type']}", (50, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0,255,0), 4)
                    _, buf = cv2.imencode('.jpg', frame)
                    yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
                break # Stop stream
            # If bytes, it's a video frame
            yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + item + b'\r\n')
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/check_status')
def check_status():
    if cam.last_identified_type:
        return jsonify({"status": "IDENTIFIED", "type": cam.last_identified_type})
    return jsonify({"status": "WAITING"})

# --- FIX IS HERE IN THROW_FEED ---
@app.route('/throw_waste_feed')
def throw_feed():
    w_type = request.args.get('type', 'OTHER')
    def generate():
        for item in cam.process_throw_session(w_type):
            if isinstance(item, dict):
                # It's a status dictionary, NOT an image!
                status = item['status']
                frame = item['frame']
                if status == 'SUCCESS':
                    try:
                        conn = get_db_connection()
                        c = conn.cursor()
                        c.execute("INSERT INTO waste_logs (user_id, waste_type, points_awarded) VALUES (%s,%s,%s)",
                                  (cam.current_user_id, item['type'], item['points']))
                        if item['points']>0:
                            c.execute("UPDATE users SET total_points = total_points + %s WHERE user_id=%s", (item['points'], cam.current_user_id))
                        conn.commit()
                        conn.close()
                    except Exception as e: print(e)
                    
                    msg = f"+{item['points']} PTS"
                    cv2.putText(frame, msg, (50, 300), cv2.FONT_HERSHEY_SIMPLEX, 2, (0,255,0), 5)
                    _, buf = cv2.imencode('.jpg', frame)
                    yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
                elif status == 'TIMEOUT':
                     # Handle timeout frame if needed
                     pass
                break # Stop stream after result
            
            # Normal case: item is bytes (video frame)
            yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + item + b'\r\n')
            
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/admin/stats', methods=['GET'])
def admin_stats():
    try:
        conn = get_db_connection()
        c = conn.cursor(dictionary=True)
        c.execute("SELECT user_id, name, total_points, created_at FROM users ORDER BY total_points DESC")
        users = c.fetchall()
        c.execute("SELECT w.log_id, u.name, w.waste_type, w.points_awarded, w.detected_at FROM waste_logs w LEFT JOIN users u ON w.user_id = u.user_id ORDER BY w.detected_at DESC LIMIT 50")
        logs = c.fetchall()
        for u in users: u['created_at'] = str(u['created_at'])
        for l in logs: l['detected_at'] = str(l['detected_at'])
        conn.close()
        return jsonify({"status": "success", "users": users, "logs": logs})
    except Exception as e: return jsonify({"status": "error", "message": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000, threaded=True)