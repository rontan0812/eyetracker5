import cv2
import numpy as np
import datetime
import os
import sys
from mss import mss

def screen_recorder(stop_signal_path=None):
    with mss() as sct:
        monitor = sct.monitors[1]
        width = monitor["width"]
        height = monitor["height"]
        
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = f"../data/gaze_data_{timestamp}_output.mp4"
        time_path = f"../data/gaze_data_{timestamp}_output_time.txt"
        start_time = str(datetime.datetime.now().timestamp())
        with open(time_path, "w", encoding="utf-8") as f:
            f.write(start_time + "\n")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        fps = 20.0
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        print("開始")

        while True:
            if stop_signal_path and os.path.exists(stop_signal_path):
                break

            screenshot = sct.grab(monitor)
            
            frame = np.array(screenshot)
            
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
            
            out.write(frame_bgr)
            
            cv2.imshow("Screen Recorder (Press 'q' to Stop)", cv2.resize(frame_bgr, (640, 360)))
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        out.release()
        cv2.destroyAllWindows()
        print(f"終了: {output_path}")

if __name__ == "__main__":
    stop_signal_path = sys.argv[1] if len(sys.argv) > 1 else None
    screen_recorder(stop_signal_path)