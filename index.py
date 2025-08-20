
from ultralytics import YOLO
import cv2

# Usar modelo MAIOR para detecções mais consistentes
model = YOLO("yolo11n.pt")  # ⬆️ Upgrade de 'n' para 'm'

results = model.track(
    source="/home/caio/Documents/others/python-tests/yolo_env/code/2/v10.mp4", 
    show=True,
    tracker="/home/caio/Documents/others/python-tests/yolo_env/code/2/botsort_custom.yaml",
    conf=0.25,        # ⬇️ Threshold mais baixo
    iou=0.4,          # ⬇️ Menos supressão de NMS
    classes=[0],
    persist=True,
    verbose=False,
    stream=True
)

for result in results:
    pass