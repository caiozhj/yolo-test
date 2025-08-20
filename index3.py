from ultralytics import YOLO
import cv2
from collections import defaultdict
import numpy as np

# Carrega o modelo de pose
model = YOLO("yolo11n-pose.pt")
cap = cv2.VideoCapture("/home/caio/Documents/others/python-tests/yolo_env/code/2/v11.mp4")

fps = cap.get(cv2.CAP_PROP_FPS)
frame_count = 0
track_stats = defaultdict(lambda: {'first_seen': None, 'last_seen': None, 'count': 0})

# Keypoints indices (COCO dataset format)
NOSE = 0
LEFT_EYE = 1
RIGHT_EYE = 2
LEFT_EAR = 3
RIGHT_EAR = 4
LEFT_SHOULDER = 5
RIGHT_SHOULDER = 6
LEFT_ELBOW = 7
RIGHT_ELBOW = 8
LEFT_WRIST = 9
RIGHT_WRIST = 10
LEFT_HIP = 11
RIGHT_HIP = 12
LEFT_KNEE = 13
RIGHT_KNEE = 14
LEFT_ANKLE = 15
RIGHT_ANKLE = 16

def is_person_sitting(keypoints, conf_threshold=0.25):
    """
    Verifica se a pessoa está sentada usando múltiplos critérios
    """
    if keypoints is None or len(keypoints) < 17:
        return False
    
    # Pega os keypoints relevantes
    left_shoulder = keypoints[LEFT_SHOULDER]
    right_shoulder = keypoints[RIGHT_SHOULDER]
    left_hip = keypoints[LEFT_HIP]
    right_hip = keypoints[RIGHT_HIP]
    left_knee = keypoints[LEFT_KNEE]
    right_knee = keypoints[RIGHT_KNEE]
    left_ankle = keypoints[LEFT_ANKLE]
    right_ankle = keypoints[RIGHT_ANKLE]
    
    # Conta quantos keypoints têm confiança suficiente
    valid_points = 0
    sitting_criteria = 0
    
    # Critério 1: Altura joelhos vs quadris (funciona para frente/lado)
    if (left_hip[2] >= conf_threshold and right_hip[2] >= conf_threshold and
        left_knee[2] >= conf_threshold and right_knee[2] >= conf_threshold):
        
        hip_y = (left_hip[1] + right_hip[1]) / 2
        knee_y = (left_knee[1] + right_knee[1]) / 2
        
        # Se joelhos estão no nível ou abaixo dos quadris
        if knee_y >= hip_y:
            sitting_criteria += 1
    
    # Critério 2: Distância vertical entre ombros e tornozelos (pessoas sentadas são mais baixas)
    if (left_shoulder[2] >= conf_threshold and right_shoulder[2] >= conf_threshold and
        left_ankle[2] >= conf_threshold and right_ankle[2] >= conf_threshold):
        
        shoulder_y = (left_shoulder[1] + right_shoulder[1]) / 2
        ankle_y = (left_ankle[1] + right_ankle[1]) / 2
        height_ratio = (ankle_y - shoulder_y) / frame.shape[0]  # Normalizado pela altura do frame
        
        # Pessoas sentadas têm uma proporção de altura menor
        if height_ratio < 0.6:  # Ajuste este valor conforme necessário
            sitting_criteria += 1
    
    # Critério 3: Ângulo entre quadril-joelho-tornozelo (para detectar pernas dobradas)
    if (left_hip[2] >= conf_threshold and left_knee[2] >= conf_threshold and left_ankle[2] >= conf_threshold):
        # Calcula vetores para o ângulo do joelho
        hip_to_knee = np.array([left_knee[0] - left_hip[0], left_knee[1] - left_hip[1]])
        knee_to_ankle = np.array([left_ankle[0] - left_knee[0], left_ankle[1] - left_knee[1]])
        
        # Calcula o ângulo
        angle = np.degrees(np.arccos(np.dot(hip_to_knee, knee_to_ankle) / 
                                   (np.linalg.norm(hip_to_knee) * np.linalg.norm(knee_to_ankle) + 1e-8)))
        
        # Ângulos agudos (< 120°) geralmente indicam pernas dobradas (sentado)
        if 30 < angle < 120:
            sitting_criteria += 1
    
    # Critério 4: Mesmo critério para perna direita
    if (right_hip[2] >= conf_threshold and right_knee[2] >= conf_threshold and right_ankle[2] >= conf_threshold):
        hip_to_knee = np.array([right_knee[0] - right_hip[0], right_knee[1] - right_hip[1]])
        knee_to_ankle = np.array([right_ankle[0] - right_knee[0], right_ankle[1] - right_knee[1]])
        
        angle = np.degrees(np.arccos(np.dot(hip_to_knee, knee_to_ankle) / 
                           (np.linalg.norm(hip_to_knee) * np.linalg.norm(knee_to_ankle) + 1e-8)))
        
        if 30 < angle < 120:
            sitting_criteria += 1
    
    # Considera como sentado se atender a pelo menos 2 critérios
    return sitting_criteria >= 2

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
        keypoints = results[0].keypoints.data.cpu().numpy() if results[0].keypoints is not None else None
        
        valid_track_ids = []
        
        for i, track_id in enumerate(track_ids):
            if keypoints is not None and i < len(keypoints):
                person_keypoints = keypoints[i]
                
                # Verifica se a pessoa está sentada
                if is_person_sitting(person_keypoints):
                    valid_track_ids.append(track_id)
                    
                    if track_stats[track_id]['first_seen'] is None:
                        track_stats[track_id]['first_seen'] = frame_count
                    
                    track_stats[track_id]['last_seen'] = frame_count
                    track_stats[track_id]['count'] += 1
                    
                    # Mostrar tempo atual no frame
                    duration = (frame_count - track_stats[track_id]['first_seen']) / fps
                    
                    cv2.putText(annotated_frame, f"ID {track_id} (SENTADO): {duration:.1f}s", 
                               (10, 30 + len(valid_track_ids) * 30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                else:
                    # Mostrar que foi detectado mas não está sentado (para debug)
                    cv2.putText(annotated_frame, f"ID {track_id} (EM PE)", 
                               (10, 30 + (len(valid_track_ids) + i) * 30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    
    cv2.imshow('Tracking Pessoas Sentadas', annotated_frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
    
    frame_count += 1

cap.release()
cv2.destroyAllWindows()

# Relatório final apenas para pessoas sentadas
print("📋 RELATÓRIO FINAL - PESSOAS SENTADAS:")
for track_id, stats in track_stats.items():
    if stats['first_seen'] is not None and stats['count'] > 0:
        duration_frames = stats['last_seen'] - stats['first_seen'] + 1
        duration_seconds = duration_frames / fps
        detection_ratio = stats['count'] / duration_frames
        print(f"Pessoa ID {track_id}: {duration_seconds:.2f}s (sentada, {detection_ratio:.1%} detecções)")