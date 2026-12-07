"""
Detect obstacles (non-person objects) on reference frame 1236 using yolov8n.
Saves results to eval_cache for use by the dashboard renderer.
"""
import sys
sys.path.insert(0, r"d:\CrowdDensity")

from ultralytics import YOLO
import numpy as np

IMG_DIRS = {
    'view1': r'CityStreet\CityStreet_zip\CityStreet\CityStreet\image_frames\camera1',
    'view2': r'CityStreet\CityStreet_zip\CityStreet\CityStreet\image_frames\camera3',
    'view3': r'CityStreet\CityStreet_zip\CityStreet\CityStreet\image_frames\camera4',
}

# COCO classes that represent physical obstacles blocking walkable floor space
OBSTACLE_CLASSES = {
    2: 'car', 5: 'bus', 7: 'truck',
    9: 'traffic light', 13: 'bench',
    24: 'backpack', 28: 'suitcase',
    56: 'chair', 58: 'potted plant', 60: 'dining table'
}

model = YOLO(r'd:\CrowdDensity\yolov8n.pt')

fid = 1236
all_obs = {}
for v, d in IMG_DIRS.items():
    img_path = rf'd:\CrowdDensity\{d}\frame_{fid:04d}.jpg'
    results = model(img_path, conf=0.25, classes=list(OBSTACLE_CLASSES.keys()), verbose=False)
    boxes = results[0].boxes
    obs_boxes = []
    if boxes is not None and len(boxes):
        xyxy = boxes.xyxy.cpu().numpy()
        cls  = boxes.cls.cpu().numpy().astype(int)
        conf = boxes.conf.cpu().numpy()
        for i in range(len(xyxy)):
            obs_boxes.append({
                'box':   xyxy[i].tolist(),
                'cls':   int(cls[i]),
                'label': OBSTACLE_CLASSES.get(int(cls[i]), str(cls[i])),
                'conf':  float(conf[i])
            })
    all_obs[v] = obs_boxes
    print(f'{v}: {len(obs_boxes)} obstacles')
    for o in obs_boxes:
        print(f"  {o['label']} conf={o['conf']:.2f}")

import json
with open(r'd:\CrowdDensity\eval_cache\obstacle_detections_frame1236.json', 'w') as f:
    json.dump(all_obs, f, indent=2)
print('Saved obstacle detections.')
