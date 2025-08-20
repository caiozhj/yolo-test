from ultralytics import YOLO
import cv2
from collections import defaultdict
import numpy as np

# Desativa qualquer visualização automática do OpenCV
cv2.setNumThreads(0)

# Carrega modelos específicos
model_people = YOLO("yolo11n.pt")  # Para pessoas
model_furniture = YOLO("yolo11n.pt")  # Para móveis (vamos tentar detectar mesas)
cap = cv2.VideoCapture("/home/caio/Documents/others/python-tests/yolo_env/code/2/v10.mp4")

fps = cap.get(cv2.CAP_PROP_FPS)
frame_count = 0

# Dicionários para tracking
track_stats = defaultdict(lambda: {'first_seen': None, 'last_seen': None, 'count': 0, 'near_table': 0})
table_stats = defaultdict(lambda: {'occupied_time': 0, 'position': None, 'class_name': ''})

# Classes COCO - vamos listar todas as classes de móveis possíveis
PERSON_CLASS = 0
# Possíveis classes de móveis no COCO
FURNITURE_CLASSES = {
    56: 'chair',
    57: 'couch',
    60: 'dining table',
    62: 'tv',
    63: 'laptop',
    64: 'mouse',
    65: 'remote',
    66: 'keyboard',
    67: 'cell phone',
    68: 'microwave',
    69: 'oven',
    70: 'toaster',
    71: 'sink',
    72: 'refrigerator'
}

# Classes que consideramos como "mesas"
TABLE_LIKE_CLASSES = [60, 56, 57]  # dining table, chair, couch

def calculate_distance(box1, box2):
    """Calcula a distância entre centros de bounding boxes"""
    x1_center = (box1[0] + box1[2]) / 2
    y1_center = (box1[1] + box1[3]) / 2
    x2_center = (box2[0] + box2[2]) / 2
    y2_center = (box2[1] + box2[3]) / 2
    return np.sqrt((x2_center - x1_center)**2 + (y2_center - y1_center)**2)

def is_near_furniture(person_box, furniture_box, max_distance_ratio=0.5):
    """Verifica se pessoa está próxima do móvel"""
    distance = calculate_distance(person_box, furniture_box)
    person_height = person_box[3] - person_box[1]
    return distance < person_height * max_distance_ratio

def draw_detection(frame, box, color, label, confidence=None):
    """Desenha uma detecção manualmente"""
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    text = f"{label}"
    if confidence is not None:
        text += f" {confidence:.2f}"
    cv2.putText(frame, text, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

# Verifica se a janela já existe, se não, cria
window_name = 'Detecção de Mesas Ocupadas'
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

print("Iniciando detecção...")
print("Classes de móveis disponíveis:")
for class_id, class_name in FURNITURE_CLASSES.items():
    print(f"  {class_id}: {class_name}")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    # Cria uma cópia do frame para anotações
    annotated_frame = frame.copy()
    
    # Detecta pessoas
    try:
        people_results = model_people.track(
            frame,
            conf=0.3,
            iou=0.4,
            classes=[PERSON_CLASS],
            persist=True,
            verbose=False
        )
    except Exception as e:
        print(f"Erro na detecção de pessoas: {e}")
        continue
    
    # Detecta móveis (com confiança mais baixa)
    try:
        furniture_results = model_furniture(
            frame,
            conf=0.2,  # Confiança mais baixa para móveis
            iou=0.3,
            verbose=False
        )
    except Exception as e:
        print(f"Erro na detecção de móveis: {e}")
        continue
    
    # Listas para armazenar detecções
    people = []
    furniture_items = []
    
    # Processa detecções de pessoas
    if people_results and people_results[0].boxes is not None:
        boxes = people_results[0].boxes.xyxy.cpu().numpy()
        confidences = people_results[0].boxes.conf.cpu().numpy()
        classes = people_results[0].boxes.cls.cpu().numpy()
        
        track_ids = []
        if people_results[0].boxes.id is not None:
            track_ids = people_results[0].boxes.id.int().cpu().tolist()
        else:
            track_ids = [None] * len(boxes)
        
        for i, (box, conf, cls, track_id) in enumerate(zip(boxes, confidences, classes, track_ids)):
            if cls == PERSON_CLASS:
                people.append({'box': box, 'track_id': track_id, 'confidence': conf})
                draw_detection(annotated_frame, box, (0, 255, 0), "Pessoa", conf)
    
    # Processa detecções de móveis
    if furniture_results and furniture_results[0].boxes is not None:
        boxes = furniture_results[0].boxes.xyxy.cpu().numpy()
        confidences = furniture_results[0].boxes.conf.cpu().numpy()
        classes = furniture_results[0].boxes.cls.cpu().numpy()
        
        for i, (box, conf, cls) in enumerate(zip(boxes, confidences, classes)):
            class_id = int(cls)
            if class_id in FURNITURE_CLASSES:
                class_name = FURNITURE_CLASSES[class_id]
                furniture_items.append({
                    'box': box, 
                    'class_id': class_id,
                    'class_name': class_name,
                    'confidence': conf,
                    'furniture_id': len(furniture_items)
                })
                
                # Desenha móvel com cor baseada no tipo
                if class_id == 60:  # dining table
                    color = (255, 0, 0)  # Vermelho para mesas
                elif class_id == 56:  # chair
                    color = (0, 255, 255)  # Amarelo para cadeiras
                else:
                    color = (200, 200, 200)  # Cinza para outros móveis
                
                draw_detection(annotated_frame, box, color, class_name, conf)
    
    # Verifica proximidade entre pessoas e móveis (especialmente mesas)
    occupied_furniture = set()
    
    for person in people:
        if person['track_id'] is not None:
            if track_stats[person['track_id']]['first_seen'] is None:
                track_stats[person['track_id']]['first_seen'] = frame_count
            track_stats[person['track_id']]['last_seen'] = frame_count
            track_stats[person['track_id']]['count'] += 1
        
        person_near_furniture = False
        
        for furniture in furniture_items:
            if is_near_furniture(person['box'], furniture['box']):
                person_near_furniture = True
                furniture_id = furniture['furniture_id']
                occupied_furniture.add(furniture_id)
                
                if person['track_id'] is not None:
                    track_stats[person['track_id']]['near_table'] += 1
                
                # Desenha linha de conexão apenas para mesas
                if furniture['class_id'] in TABLE_LIKE_CLASSES:
                    person_center = ((person['box'][0] + person['box'][2]) / 2, 
                                   (person['box'][1] + person['box'][3]) / 2)
                    furniture_center = ((furniture['box'][0] + furniture['box'][2]) / 2, 
                                      (furniture['box'][1] + furniture['box'][3]) / 2)
                    
                    cv2.line(annotated_frame, 
                             (int(person_center[0]), int(person_center[1])),
                             (int(furniture_center[0]), int(furniture_center[1])),
                             (0, 255, 255), 2)
                break
    
    # Atualiza status dos móveis (especialmente mesas)
    for furniture in furniture_items:
        furniture_id = furniture['furniture_id']
        is_occupied = furniture_id in occupied_furniture
        
        if is_occupied and furniture['class_id'] in TABLE_LIKE_CLASSES:
            table_stats[furniture_id]['occupied_time'] += 1
            table_stats[furniture_id]['position'] = furniture['box']
            table_stats[furniture_id]['class_name'] = furniture['class_name']
            
            # Destaca móvel ocupado
            x1, y1, x2, y2 = map(int, furniture['box'])
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 0, 255), 4)
            cv2.putText(annotated_frame, f"{furniture['class_name'].upper()} OCUPADA", 
                       (x1, y1-30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    
    # Mostra estatísticas no frame
    cv2.putText(annotated_frame, f"Frame: {frame_count}", (10, 30), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    # Conta apenas móveis do tipo mesa
    tables_count = sum(1 for f in furniture_items if f['class_id'] in TABLE_LIKE_CLASSES)
    occupied_tables_count = sum(1 for fid in occupied_furniture 
                              if furniture_items[fid]['class_id'] in TABLE_LIKE_CLASSES)
    
    cv2.putText(annotated_frame, f"Mesas: {tables_count} | Ocupadas: {occupied_tables_count}", (10, 60), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(annotated_frame, f"Pessoas: {len(people)}", (10, 90), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(annotated_frame, f"Móveis: {len(furniture_items)}", (10, 120), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    # Mostra pessoas perto de mesas
    sitting_count = sum(1 for person in people if person['track_id'] is not None and track_stats[person['track_id']]['near_table'] > 0)
    cv2.putText(annotated_frame, f"Pessoas em mesas: {sitting_count}", (10, 150), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    # Mostra apenas UMA janela
    cv2.imshow(window_name, annotated_frame)
    
    # Controle de saída
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
        break
    elif key == ord(' '):  # Pausa com espaço
        cv2.waitKey(0)
    
    frame_count += 1

# Garante que todas as janelas são fechadas
cv2.destroyAllWindows()
cv2.waitKey(1)
cap.release()

# Relatório final
print("\n📋 RELATÓRIO FINAL - DETECÇÃO DE MÓVEIS")
print("=" * 60)

# Lista todos os móveis detectados
print("MÓVEIS DETECTADOS:")
furniture_count = {}
for fid, stats in table_stats.items():
    if stats['class_name']:
        if stats['class_name'] not in furniture_count:
            furniture_count[stats['class_name']] = 0
        furniture_count[stats['class_name']] += 1

for furniture_type, count in furniture_count.items():
    print(f"  {furniture_type}: {count}")

# Relatório de ocupação
print("\n📋 OCUPAÇÃO DE MESAS")
print("=" * 60)
total_occupation_time = 0
mesas_detectadas = 0

for fid, stats in table_stats.items():
    if stats['class_name'] in ['dining table', 'chair', 'couch']:
        mesas_detectadas += 1
        if stats['occupied_time'] > 0:
            occupation_seconds = stats['occupied_time'] / fps
            total_occupation_time += occupation_seconds
            occupation_percentage = (stats['occupied_time'] / frame_count) * 100 if frame_count > 0 else 0
            print(f"  {stats['class_name']} {fid}: {occupation_seconds:.2f}s ocupada ({occupation_percentage:.1f}%)")

print("=" * 60)
if mesas_detectadas > 0:
    print(f"Total de mesas detectadas: {mesas_detectadas}")
    print(f"Tempo total de ocupação: {total_occupation_time:.2f}s")
else:
    print("Nenhuma mesa detectada - verifique se o modelo está detectando móveis")

# Relatório de pessoas
print("\n📋 PESSOAS DETECTADAS")
print("=" * 60)
pessoas_em_mesas = 0
for person_id, stats in track_stats.items():
    if stats['count'] > 0:
        total_time = (stats['last_seen'] - stats['first_seen'] + 1) / fps if stats['first_seen'] is not None else 0
        sitting_time = stats['near_table'] / fps
        sitting_percentage = (sitting_time / total_time * 100) if total_time > 0 else 0
        
        status = "na mesa" if stats['near_table'] > 0 else "em pé"
        print(f"  Pessoa {person_id}: {total_time:.2f}s total, {sitting_time:.2f}s {status}")

print(f"\nTotal de pessoas que usaram mesas: {pessoas_em_mesas}")