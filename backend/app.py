from flask import Flask, Response
import cv2
from modules.attendance import process_frame

app = Flask(__name__)

camera = cv2.VideoCapture(0)

def generate_frames():
    while True:
        success, frame = camera.read()
        if not success:
            break

        frame = process_frame(frame)

        _, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

# ✅ REQUIRED ROUTE (YOU WERE MISSING THIS)
@app.route('/start_attendance', methods=['POST'])
def start_attendance():
    return {"status": "started"}

# ✅ REQUIRED ROUTE
@app.route('/stop_attendance', methods=['POST'])
def stop_attendance():
    return {"status": "stopped"}

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    app.run(debug=True)