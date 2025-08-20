from ultralytics import YOLO
import cv2
from collections import defaultdict
import numpy as np

# Carrega o modelo
model = YOLO("yolo11n.pt")
cap = cv2.VideoCapture("/home/caio/Documents/others/python-tests/yolo_env/code/2/v11.mp4")

fps = cap.get(cv2.CAP_PROP_FPS)
frame_count = 0

# Dicionário para tracking de mesas
table_stats = defaultdict(lambda: {
    'first_seen': None, 
    'last_seen': None, 
    'count': 0,
    'position': None,
    'track_id': None
})

# Classes COCO - mesa de jantar
TABLE_CLASS = 60

# Lista para armazenar mesas entre frames
previous_tables = []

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

def assign_table_id(new_table_box, previous_tables, iou_threshold=0.3):
    """Atribui ID para mesa baseado na posição anterior"""
    for table_data in previous_tables:
        iou = calculate_iou(table_data['box'], new_table_box)
        if iou > iou_threshold:
            return table_data['track_id']
    return len(table_stats)  # Novo ID

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    # Detecta mesas
    results = model(
        frame,
        conf=0.2,  # Confiança um pouco maior para mesas
        iou=0.4,
        classes=[TABLE_CLASS],  # Apenas mesas
        verbose=False
    )
    
    annotated_frame = frame.copy()
    current_tables = []
    
    if results[0].boxes is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        confidences = results[0].boxes.conf.cpu().numpy()
        
        for i, (box, conf) in enumerate(zip(boxes, confidences)):
            x1, y1, x2, y2 = map(int, box)
            
            # Atribui ID baseado na posição anterior
            table_id = assign_table_id(box, previous_tables)
            
            # Atualiza estatísticas da mesa
            if table_stats[table_id]['first_seen'] is None:
                table_stats[table_id]['first_seen'] = frame_count
                table_stats[table_id]['track_id'] = table_id
            
            table_stats[table_id]['last_seen'] = frame_count
            table_stats[table_id]['count'] += 1
            table_stats[table_id]['position'] = box
            
            # Armazena mesa atual
            current_tables.append({
                'box': box,
                'track_id': table_id,
                'confidence': conf
            })
            
            # Desenha a mesa
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
            
            # Mostra ID e confiança
            duration = (frame_count - table_stats[table_id]['first_seen']) / fps
            cv2.putText(annotated_frame, f"Mesa {table_id} ({conf:.2f})", 
                       (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.putText(annotated_frame, f"{duration:.1f}s", 
                       (x1, y1-40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    # Atualiza lista de mesas anteriores
    previous_tables = current_tables
    
    # Mostra estatísticas no frame
    cv2.putText(annotated_frame, f"Frame: {frame_count}", (10, 30), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(annotated_frame, f"Mesas detectadas: {len(current_tables)}", (10, 60), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(annotated_frame, f"Total de mesas: {len(table_stats)}", (10, 90), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    cv2.imshow('Tracking de Mesas', annotated_frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
    
    frame_count += 1

cap.release()
cv2.destroyAllWindows()

# Relatório final
print("📋 RELATÓRIO FINAL - MESAS DETECTADAS")
print("=" * 50)

for table_id, stats in table_stats.items():
    if stats['first_seen'] is not None:
        duration_frames = stats['last_seen'] - stats['first_seen'] + 1
        duration_seconds = duration_frames / fps
        detection_percentage = (stats['count'] / duration_frames) * 100
        
        print(f"Mesa ID {table_id}:")
        print(f"  Tempo detectada: {duration_seconds:.2f}s")
        print(f"  Detecções: {stats['count']} frames")
        print(f"  Taxa de detecção: {detection_percentage:.1f}%")
        print(f"  Primeira detecção: frame {stats['first_seen']}")
        print(f"  Última detecção: frame {stats['last_seen']}")
        print()

print("=" * 50)
print(f"Total de mesas únicas detectadas: {len([t for t in table_stats.values() if t['first_seen'] is not None])}")