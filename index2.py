from ultralytics import YOLO
import cv2
from collections import defaultdict

model = YOLO("yolo11n.pt")
cap = cv2.VideoCapture("/home/caio/Documents/others/python-tests/yolo_env/code/2/v11.mp4")

fps = cap.get(cv2.CAP_PROP_FPS)
frame_count = 0
track_stats = defaultdict(lambda: {'first_seen': None, 'last_seen': None, 'count': 0})

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    results = model.track(
        frame,
        tracker="/home/caio/Documents/others/python-tests/yolo_env/code/2/botsort_custom.yaml",
        conf=0.25,
        iou=0.4,
        classes=[0],
        persist=True,
        verbose=False
    )
    
    annotated_frame = results[0].plot()
    
    if results[0].boxes and results[0].boxes.id is not None:
        track_ids = results[0].boxes.id.int().cpu().tolist()
        
        for track_id in track_ids:
            if track_stats[track_id]['first_seen'] is None:
                track_stats[track_id]['first_seen'] = frame_count
            
            track_stats[track_id]['last_seen'] = frame_count
            track_stats[track_id]['count'] += 1
            
            # Mostrar tempo atual no frame
            current_time = frame_count / fps
            duration = (frame_count - track_stats[track_id]['first_seen']) / fps
            
            cv2.putText(annotated_frame, f"ID {track_id}: {duration:.1f}s", 
                       (10, 30 + track_ids.index(track_id) * 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    cv2.imshow('Tracking com Tempo', annotated_frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
    
    frame_count += 1

cap.release()
cv2.destroyAllWindows()

# Relatório final
print("📋 RELATÓRIO FINAL DE TEMPOS:")
for track_id, stats in track_stats.items():
    if stats['first_seen'] is not None:
        duration_frames = stats['last_seen'] - stats['first_seen'] + 1
        duration_seconds = duration_frames / fps
        print(f"Pessoa ID {track_id}: {duration_seconds:.2f}s")