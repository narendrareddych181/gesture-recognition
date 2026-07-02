import cv2
import mediapipe as mp
import numpy as np
import pyautogui
import pyttsx3
import threading
import time
from flask import Flask, render_template, jsonify

# Initialize Flask app
app = Flask(__name__)


class GestureRecognitionSystem:
    def __init__(self):
        # MediaPipe setup
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.mp_draw = mp.solutions.drawing_utils
        
        # Text-to-speech setup
        self.tts_engine = pyttsx3.init()
        self.tts_engine.setProperty('rate', 150)
        
        # Screen dimensions for virtual mouse
        self.screen_width, self.screen_height = pyautogui.size()
        pyautogui.FAILSAFE = False
        
        # System state variables
        self.cap = None
        self.running = False
        self.current_module = None
        self.current_gesture = "None"
        self.last_gesture_time = time.time()
        self.last_click_time = time.time()
    
    def speak_gesture(self, gesture):
        """Speak detected gesture"""
        def tts_thread():
            self.tts_engine.say(f"Gesture detected: {gesture}")
            self.tts_engine.runAndWait()
        threading.Thread(target=tts_thread, daemon=True).start()
    
    def calculate_distance(self, point1, point2):
        """Calculate distance between two points"""
        return np.sqrt((point1[0] - point2[0]) ** 2 + (point1[1] - point2[1]) ** 2)
    
    def calculate_angle(self, point1, point2, point3):
        """Calculate angle between three points"""
        vector1 = np.array([point1[0] - point2[0], point1[1] - point2[1]])
        vector2 = np.array([point3[0] - point2[0], point3[1] - point2[1]])
        
        dot_product = np.dot(vector1, vector2)
        magnitude1 = np.linalg.norm(vector1)
        magnitude2 = np.linalg.norm(vector2)
        
        if magnitude1 == 0 or magnitude2 == 0:
            return 0
        
        cos_angle = dot_product / (magnitude1 * magnitude2)
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        angle = np.arccos(cos_angle)
        return np.degrees(angle)
    
    def detect_gesture(self, landmarks):
        """Detect hand gestures with enhanced recognition"""
        thumb_tip = landmarks[4]
        thumb_ip = landmarks[3]
        thumb_mcp = landmarks[2]
        index_tip = landmarks[8]
        index_pip = landmarks[6]
        index_mcp = landmarks[5]
        middle_tip = landmarks[12]
        middle_pip = landmarks[10]
        middle_mcp = landmarks[9]
        ring_tip = landmarks[16]
        ring_pip = landmarks[14]
        ring_mcp = landmarks[13]
        pinky_tip = landmarks[20]
        pinky_pip = landmarks[18]
        pinky_mcp = landmarks[17]
        wrist = landmarks[0]
        
        fingers_up = []
        
        # Thumb (horizontal movement)
        if thumb_tip[0] > thumb_ip[0]:  # Right hand
            fingers_up.append(1)
        else:  # Left hand
            fingers_up.append(0)
        
        # Other fingers (vertical movement)
        finger_tips = [index_tip, middle_tip, ring_tip, pinky_tip]
        finger_pips = [index_pip, middle_pip, ring_pip, pinky_pip]
        
        for tip, pip in zip(finger_tips, finger_pips):
            fingers_up.append(1 if tip[1] < pip[1] else 0)
        
        total_fingers = sum(fingers_up)
        
        # Basic gestures
        if fingers_up == [1, 0, 0, 0, 0]:
            return "Thumbs Up", fingers_up
        elif total_fingers == 2 and fingers_up[0] == 1 and fingers_up[1] == 1:
            if self.calculate_distance(thumb_tip, index_tip) < 0.05:
                return "OK Sign", fingers_up
        elif fingers_up == [0, 1, 1, 0, 0]:
            return "Peace Sign", fingers_up
        elif total_fingers == 0:
            return "Fist", fingers_up
        elif total_fingers == 5:
            return "Open Palm", fingers_up
        elif fingers_up == [0, 1, 0, 0, 0]:
            return "Point", fingers_up
        
        # Enhanced gestures
        if fingers_up == [0, 1, 0, 0, 1]:
            # Check Spiderman first
            middle_bent = middle_tip[1] > middle_pip[1]
            ring_bent = ring_tip[1] > ring_pip[1]
            if middle_bent and ring_bent:
                return "Spiderman", fingers_up
            return "Rock and Roll", fingers_up
        
        if fingers_up == [1, 0, 0, 0, 1]:
            middle_curled = (middle_tip[1] > middle_pip[1] and ring_tip[1] > ring_pip[1] and index_tip[1] > index_pip[1])
            if middle_curled:
                return "Shake", fingers_up
            return "Call Me", fingers_up
        
        if fingers_up == [1, 1, 0, 0, 0]:
            thumb_index_angle = self.calculate_angle(thumb_tip, thumb_mcp, index_tip)
            if 80 < thumb_index_angle < 100:
                return "Gun", fingers_up
            thumb_index_angle_wrist = self.calculate_angle(thumb_tip, wrist, index_tip)
            if 70 < thumb_index_angle_wrist < 110:
                return "L Shape", fingers_up
            distance = self.calculate_distance(thumb_tip, index_tip)
            if 0.02 < distance < 0.08:
                return "Finger Heart", fingers_up
        
        if fingers_up == [0, 1, 1, 1, 0]:
            return "Three", fingers_up
        if fingers_up == [0, 1, 1, 1, 1]:
            return "Four", fingers_up
        
        if total_fingers == 5:
            fingertips_up = all(tip[1] < mcp[1] for tip, mcp in zip([index_tip, middle_tip, ring_tip, pinky_tip], [index_mcp, middle_mcp, ring_mcp, pinky_mcp]))
            if fingertips_up:
                return "Stop", fingers_up
        
        if fingers_up == [0, 1, 1, 0, 0]:
            finger_distance = self.calculate_distance(index_tip, middle_tip)
            if finger_distance > 0.05:
                return "Victory", fingers_up
        
        if fingers_up == [0, 0, 1, 0, 0]:
            return "Middle Finger", fingers_up
        
        if total_fingers == 1:
            if fingers_up[1] == 1:
                return "One", fingers_up
            elif fingers_up[0] == 1:
                return "Thumbs Up", fingers_up
        if total_fingers == 2:
            if fingers_up[1] == 1 and fingers_up[2] == 1:
                return "Two", fingers_up
        
        return "None", fingers_up
    
    def virtual_mouse_control(self, landmarks, fingers_up, frame):
        index_tip = landmarks[8]
        thumb_tip = landmarks[4]
        
        x = int(index_tip[0] * self.screen_width)
        y = int(index_tip[1] * self.screen_height)
        
        current_x, current_y = pyautogui.position()
        smooth_x = int(current_x * 0.8 + x * 0.2)
        smooth_y = int(current_y * 0.8 + y * 0.2)
        
        if fingers_up[1] == 1:
            pyautogui.moveTo(smooth_x, smooth_y)
            cv2.circle(frame, (int(index_tip[0] * frame.shape[1]), int(index_tip[1] * frame.shape[0])), 8, (0, 255, 0), -1)
        
        current_time = time.time()
        if current_time - self.last_click_time > 1:
            if fingers_up[0] == 1 and fingers_up[1] == 1:
                distance = self.calculate_distance(thumb_tip, index_tip)
                if distance < 0.04:
                    pyautogui.click()
                    self.last_click_time = current_time
                    cv2.putText(frame, "PINCH CLICK", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            elif fingers_up[2] == 1 and sum(fingers_up) == 1:
                pyautogui.rightClick()
                self.last_click_time = current_time
                cv2.putText(frame, "RIGHT CLICK", (50, 140), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 255), 2)
            elif fingers_up == [0, 0, 0, 0, 0]:
                pyautogui.doubleClick()
                self.last_click_time = current_time
                cv2.putText(frame, "DOUBLE CLICK", (50, 180), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
        
        if sum(fingers_up) == 5:
            hand_center_y = sum(lm[1] for lm in landmarks) / len(landmarks)
            if hand_center_y < 0.4:
                pyautogui.scroll(1)
                cv2.putText(frame, "SCROLL UP", (50, 220), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            elif hand_center_y > 0.6:
                pyautogui.scroll(-1)
                cv2.putText(frame, "SCROLL DOWN", (50, 220), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    
    def process_frame(self, frame):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)
        
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                self.mp_draw.draw_landmarks(frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)
                landmarks = []
                for lm in hand_landmarks.landmark:
                    landmarks.append([lm.x, lm.y])
                
                gesture, fingers_up = self.detect_gesture(landmarks)
                self.current_gesture = gesture
                
                if self.current_module == "gesture_detection":
                    if gesture != "None" and time.time() - self.last_gesture_time > 2:
                        self.speak_gesture(gesture)
                        self.last_gesture_time = time.time()
                    
                    color = (0, 255, 0) if gesture != "None" else (0, 0, 255)
                    cv2.putText(frame, f"Gesture: {gesture}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
                    
                    finger_names = ["Thumb", "Index", "Middle", "Ring", "Pinky"]
                    for i, (name, status) in enumerate(zip(finger_names, fingers_up)):
                        color = (0, 255, 0) if status else (0, 0, 255)
                        cv2.putText(frame, f"{name}: {'Up' if status else 'Down'}", (10, 80 + i * 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                
                elif self.current_module == "virtual_mouse":
                    self.virtual_mouse_control(landmarks, fingers_up, frame)
                    cv2.putText(frame, "Virtual Mouse Mode", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
                    cv2.putText(frame, f"Current: {gesture}", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        else:
            self.current_gesture = "No Hand Detected"
            cv2.putText(frame, "No Hand Detected", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        cv2.putText(frame, f"Module: {self.current_module or 'None'}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, "Press 'q' to quit", (10, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        if self.current_module == "gesture_detection":
            guide_text = [
                "Gesture Guide:",
                "✋ Open Palm | ✊ Fist | 👍 Thumbs Up",
                "☝ Point | ✌ Peace | 🤟 Rock&Roll",
                "🤙 Call Me | 🔫 Gun | ❤ Finger Heart",
                "🛑 Stop | 🤘 Shake | 🖕 Middle Finger"
            ]
            for i, text in enumerate(guide_text):
                cv2.putText(frame, text, (frame.shape[1] - 400, 30 + i * 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return frame
    
    def start_camera(self, module_name):
        if module_name == "game_control":
            print("Game control module has been removed from this version.")
            return
        
        self.current_module = module_name
        self.cap = cv2.VideoCapture(0)
        
        if not self.cap.isOpened():
            print("Error: Could not open camera")
            return
        
        self.running = True
        
        print(f"Starting {module_name} module...")
        print("Press 'q' in the camera window to stop")
        print("\n📚 Available Gestures:")
        print("• Basic: Fist, Open Palm, Thumbs Up, Point, Peace Sign")
        print("• Advanced: Rock&Roll, Call Me, Gun, Finger Heart, Shake")
        print("• Counting: One, Two, Three, Four")
        print("• Special: OK Sign, Stop, Victory, L Shape, Middle Finger")
        
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                print("Failed to read from camera")
                break
            
            frame = cv2.flip(frame, 1)
            processed_frame = self.process_frame(frame)
            
            cv2.imshow('Enhanced Hand Gesture Recognition', processed_frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        self.stop_camera()
    
    def stop_camera(self):
        self.running = False
        self.current_module = None
        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()
        print("Camera stopped")

# Initialize system
gesture_system = GestureRecognitionSystem()

# Flask routes
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/start/<module_name>')
def start_module(module_name):
    try:
        if module_name == "game_control":
            return jsonify({"status": "error", "message": "Game control module has been removed"})
        
        if not gesture_system.running:
            threading.Thread(target=gesture_system.start_camera, args=(module_name,), daemon=True).start()
            return jsonify({"status": "success", "message": f"{module_name} started"})
        else:
            return jsonify({"status": "error", "message": "System already running"})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)})


@app.route('/stop')
def stop_module():
    try:
        gesture_system.stop_camera()
        return jsonify({"status": "success", "message": "System stopped"})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)})


@app.route('/status')
def get_status():
    return jsonify({
        "running": gesture_system.running,
        "current_module": gesture_system.current_module,
        "current_gesture": gesture_system.current_gesture
    })


@app.route('/gestures')
def get_gestures():
    gestures = [
        {"name": "Fist", "description": "Closed fist - all fingers down"},
        {"name": "Open Palm", "description": "All fingers extended"},
        {"name": "Thumbs Up", "description": "Only thumb extended"},
        {"name": "Point", "description": "Only index finger extended"},
        {"name": "Peace Sign", "description": "Index and middle fingers up"},
        {"name": "OK Sign", "description": "Thumb and index forming circle"},
        {"name": "Rock and Roll", "description": "Index and pinky up"},
        {"name": "Call Me", "description": "Thumb and pinky extended"},
        {"name": "Gun", "description": "Thumb and index in L shape"},
        {"name": "Finger Heart", "description": "Thumb and index forming heart"},
        {"name": "Shake", "description": "Thumb and pinky up (hang loose)"},
        {"name": "Victory", "description": "Index and middle fingers in V"},
        {"name": "Stop", "description": "Open palm facing forward"},
        {"name": "L Shape", "description": "Thumb and index perpendicular"},
        {"name": "One", "description": "Index finger up"},
        {"name": "Two", "description": "Index and middle up"},
        {"name": "Three", "description": "Index, middle, ring up"},
        {"name": "Four", "description": "Four fingers up"},
        {"name": "Spiderman", "description": "Web shooter gesture"},
        {"name": "Middle Finger", "description": "Only middle finger up"}
    ]
    return jsonify({"gestures": gestures})


if __name__ == "__main__":
    print("🤚 Enhanced Hand Gesture Recognition System")
    print("=" * 50)
    print("✨ NEW FEATURES:")
    print("  • 20+ gesture recognition patterns")
    print("  • Enhanced virtual mouse with pinch-to-click")
    print("  • Real-time finger status display")
    print("  • Improved gesture accuracy")
    print("  • Game control module removed")
    print("=" * 50)
    print("🌐 Starting web server...")
    print("📷 Make sure your camera is connected")
    print("🎯 Open http://localhost:5000 in your browser")
    print("=" * 50)
    
    app.run(debug=True, port=5000, use_reloader=False)
