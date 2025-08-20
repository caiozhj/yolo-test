from ultralytics import YOLO
import cv2
from collections import defaultdict
import numpy as np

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
    'missed_frames': 0
})

# Classes COCO - mesa de jantar
TABLE_CLASS = 60

# Configurações do tracker
MAX_MISSED_FRAMES = 30  # Frames que uma mesa pode ficar sem ser detectada
IOU_THRESHOLD = 0.2     # Threshold mais baixo para matching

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

def find_best_matching_table(new_box, active_tables, iou_threshold=IOU_THRESHOLD):
    """Encontra a melhor mesa correspondente para uma nova detecção"""
    best_match_id = None
    best_iou = iou_threshold
    
    for table_id, stats in active_tables.items():
        if stats['position'] is not None:
            iou = calculate_iou(new_box, stats['position'])
            if iou > best_iou:
                best_iou = iou
                best_match_id = table_id
    
    # Se não encontrou por IoU, tenta por proximidade do centro
    if best_match_id is None:
        new_center = calculate_center(new_box)
        best_distance = float('inf')
        
        for table_id, stats in active_tables.items():
            if stats['position'] is not None:
                table_center = calculate_center(stats['position'])
                distance = calculate_distance(new_center, table_center)
                
                # Distância máxima permitida (baseada no tamanho da mesa)
                table_width = stats['position'][2] - stats['position'][0]
                max_allowed_distance = table_width * 0.5
                
                if distance < max_allowed_distance and distance < best_distance:
                    best_distance = distance
                    best_match_id = table_id
    
    return best_match_id

# Lista de todas as mesas já detectadas (não apenas do frame anterior)
all_tables_history = []

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    # Detecta mesas
    results = model(
        frame,
        conf=0.1,
        iou=0.4,
        classes=[TABLE_CLASS],
        verbose=False
    )
    
    annotated_frame = frame.copy()
    current_detections = []
    
    # Coleta detecções atuais
    if results[0].boxes is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        confidences = results[0].boxes.conf.cpu().numpy()
        
        for i, (box, conf) in enumerate(zip(boxes, confidences)):
            current_detections.append({
                'box': box,
                'confidence': conf
            })
    
    # Primeiro: atualiza contador de frames perdidos para todas as mesas ativas
    for table_id in list(table_stats.keys()):
        if table_stats[table_id]['active']:
            table_stats[table_id]['missed_frames'] += 1
            if table_stats[table_id]['missed_frames'] > MAX_MISSED_FRAMES:
                table_stats[table_id]['active'] = False  # Mesa considerada perdida
    
    # Segundo: processa detecções atuais
    used_table_ids = set()
    
    for detection in current_detections:
        box = detection['box']
        conf = detection['confidence']
        
        # Encontra mesas ativas (não apenas do frame anterior)
        active_tables = {tid: stats for tid, stats in table_stats.items() 
                        if stats['active'] and tid not in used_table_ids}
        
        # Tenta encontrar matching com mesas existentes
        best_match_id = find_best_matching_table(box, active_tables)
        
        if best_match_id is not None:
            # Usa ID existente
            table_id = best_match_id
            used_table_ids.add(table_id)
        else:
            # Nova mesa - encontra o próximo ID disponível
            table_id = 0
            while table_id in table_stats and table_stats[table_id]['first_seen'] is not None:
                table_id += 1
        
        # Atualiza estatísticas
        if table_stats[table_id]['first_seen'] is None:
            table_stats[table_id]['first_seen'] = frame_count
            table_stats[table_id]['track_id'] = table_id
        
        table_stats[table_id]['last_seen'] = frame_count
        table_stats[table_id]['count'] += 1
        table_stats[table_id]['position'] = box
        table_stats[table_id]['active'] = True
        table_stats[table_id]['missed_frames'] = 0
        
        detection['track_id'] = table_id
        
        # Desenha a mesa
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
        
        # Mostra ID e confiança
        duration = (frame_count - table_stats[table_id]['first_seen']) / fps
        cv2.putText(annotated_frame, f"Mesa {table_id} ({conf:.2f})", 
                   (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.putText(annotated_frame, f"{duration:.1f}s", 
                   (x1, y1-35), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    
    # Atualiza histórico
    all_tables_history.append(current_detections)
    
    # Mostra estatísticas no frame
    active_count = sum(1 for stats in table_stats.values() if stats['active'])
    cv2.putText(annotated_frame, f"Frame: {frame_count}", (10, 30), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(annotated_frame, f"Mesas ativas: {active_count}", (10, 55), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(annotated_frame, f"Detecções: {len(current_detections)}", (10, 80), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(annotated_frame, f"Total mesas: {len(table_stats)}", (10, 105), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    cv2.imshow('Tracking de Mesas', annotated_frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
    
    frame_count += 1

cap.release()
cv2.destroyAllWindows()

# Relatório final
print("📋 RELATÓRIO FINAL - MESAS DETECTADAS")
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