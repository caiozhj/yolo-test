from ultralytics import YOLO
import cv2
from collections import defaultdict
import numpy as np
import os

# Carrega o modelo
model = YOLO("yolo11n.pt")
cap = cv2.VideoCapture("/home/caio/Documents/others/python-tests/yolo_env/code/2/v10.mp4")

fps = cap.get(cv2.CAP_PROP_FPS)
frame_count = 0

# Dicionário para tracking de mesas
table_stats = defaultdict(lambda: {
    'first_seen': None, 
    'last_seen': None, 
    'count': 0,
    'position': None,
    'track_id': None,
    'active': False,
    'missed_frames': 0  # Contador de frames sem detecção
})

# Classes COCO - mesa de jantar
TABLE_CLASS = 60

# Configurações do tracker
MAX_MISSED_FRAMES = 30  # Número máximo de frames que uma mesa pode ficar "invisível"
IOU_THRESHOLD = 0.3     # Threshold para considerar como mesma mesa

def calculate_iou(box1, box2):
    """Calcula Intersection over Union entre duas bounding boxes"""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection
    
    return intersection / union if union > 0 else 0

def calculate_center(box):
    """Calcula o centro de uma bounding box"""
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)

def calculate_distance(center1, center2):
    """Calcula distância euclidiana entre dois pontos"""
    return np.sqrt((center1[0] - center2[0])**2 + (center1[1] - center2[1])**2)

def assign_table_ids(current_detections, table_stats, max_missed_frames=MAX_MISSED_FRAMES, iou_threshold=IOU_THRESHOLD):
    """Atribui IDs para detecções atuais baseado no histórico"""
    assigned_ids = []
    used_table_ids = set()
    
    # Primeiro: tenta fazer matching por IoU com mesas ativas
    for detection in current_detections:
        best_match_id = None
        best_iou = iou_threshold
        
        for table_id, stats in table_stats.items():
            if stats['active'] and stats['position'] is not None:
                iou = calculate_iou(detection['box'], stats['position'])
                if iou > best_iou and table_id not in used_table_ids:
                    best_iou = iou
                    best_match_id = table_id
        
        if best_match_id is not None:
            detection['track_id'] = best_match_id
            used_table_ids.add(best_match_id)
        else:
            # Segundo: se não encontrou por IoU, tenta por proximidade espacial
            detection_center = calculate_center(detection['box'])
            best_distance = float('inf')
            
            for table_id, stats in table_stats.items():
                if stats['active'] and stats['position'] is not None:
                    table_center = calculate_center(stats['position'])
                    distance = calculate_distance(detection_center, table_center)
                    
                    # Usa distância relativa ao tamanho da mesa
                    table_width = stats['position'][2] - stats['position'][0]
                    table_height = stats['position'][3] - stats['position'][1]
                    max_allowed_distance = max(table_width, table_height) * 1.5
                    
                    if distance < max_allowed_distance and distance < best_distance and table_id not in used_table_ids:
                        best_distance = distance
                        best_match_id = table_id
            
            if best_match_id is not None:
                detection['track_id'] = best_match_id
                used_table_ids.add(best_match_id)
            else:
                # Nova mesa detectada
                new_id = len([t for t in table_stats.values() if t['first_seen'] is not None])
                detection['track_id'] = new_id
    
    # Atualiza status das mesas
    for table_id, stats in table_stats.items():
        if stats['active']:
            if table_id not in used_table_ids:
                stats['missed_frames'] += 1
                if stats['missed_frames'] > max_missed_frames:
                    stats['active'] = False  # Mesa "perdida"
            else:
                stats['missed_frames'] = 0  # Reset contador
    
    return current_detections

# Configurações para baixo consumo computacional
cv2.setNumThreads(1)
window_name = 'Tracking de Mesas Robusto'
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

print("Iniciando detecção de mesas com tracking robusto...")
print("Pressione 'q' para sair, 'p' para pausar")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    # Detecta mesas
    results = model(
        frame,
        conf=0.3,
        iou=0.4,
        classes=[TABLE_CLASS],
        verbose=False,
        imgsz=640
    )
    
    annotated_frame = frame.copy()
    current_detections = []
    
    if results[0].boxes is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        confidences = results[0].boxes.conf.cpu().numpy()
        
        for i, (box, conf) in enumerate(zip(boxes, confidences)):
            current_detections.append({
                'box': box,
                'confidence': conf
            })
    
    # Atribui IDs usando algoritmo robusto
    current_detections = assign_table_ids(current_detections, table_stats)
    
    # Atualiza estatísticas e desenha
    for detection in current_detections:
        table_id = detection['track_id']
        box = detection['box']
        conf = detection['confidence']
        x1, y1, x2, y2 = map(int, box)
        
        # Atualiza estatísticas da mesa
        if table_stats[table_id]['first_seen'] is None:
            table_stats[table_id]['first_seen'] = frame_count
            table_stats[table_id]['track_id'] = table_id
        
        table_stats[table_id]['last_seen'] = frame_count
        table_stats[table_id]['count'] += 1
        table_stats[table_id]['position'] = box
        table_stats[table_id]['active'] = True
        table_stats[table_id]['missed_frames'] = 0
        
        # Desenha a mesa
        color = (0, 0, 255)  # Vermelho
        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 3)
        
        # Mostra ID e confiança
        duration = (frame_count - table_stats[table_id]['first_seen']) / fps
        cv2.putText(annotated_frame, f"Mesa {table_id} ({conf:.2f})", 
                   (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.putText(annotated_frame, f"{duration:.1f}s", 
                   (x1, y1-35), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    
    # Mostra estatísticas no frame
    active_tables = sum(1 for stats in table_stats.values() if stats['active'])
    cv2.putText(annotated_frame, f"Frame: {frame_count}", (10, 30), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(annotated_frame, f"Mesas ativas: {active_tables}", (10, 55), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(annotated_frame, f"Total detectadas: {len(table_stats)}", (10, 80), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(annotated_frame, f"Detecções: {len(current_detections)}", (10, 105), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    cv2.imshow(window_name, annotated_frame)
    
    # Controle de saída
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('p'):
        while True:
            key2 = cv2.waitKey(0) & 0xFF
            if key2 == ord('p') or key2 == ord('q'):
                break
        if key2 == ord('q'):
            break
    
    frame_count += 1

cap.release()
cv2.destroyAllWindows()

# Relatório final
print("\n📋 RELATÓRIO FINAL - MESAS DETECTADAS")
print("=" * 50)

total_mesas = 0
for table_id, stats in table_stats.items():
    if stats['first_seen'] is not None:
        total_mesas += 1
        duration_frames = stats['last_seen'] - stats['first_seen'] + 1
        duration_seconds = duration_frames / fps
        detection_percentage = (stats['count'] / duration_frames) * 100
        
        status = "ATIVA" if stats['active'] else "INATIVA"
        print(f"Mesa ID {table_id} ({status}):")
        print(f"  Tempo total: {duration_seconds:.2f}s")
        print(f"  Detecções: {stats['count']} frames")
        print(f"  Taxa de detecção: {detection_percentage:.1f}%")
        print()

print("=" * 50)
print(f"Total de mesas detectadas: {total_mesas}")
print(f"Mesas ativas no final: {sum(1 for stats in table_stats.values() if stats['active'])}")
print(f"Total de frames processados: {frame_count}")