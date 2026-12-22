# - Notes:

COCO_DATASET_DIR: E:\COCO
COCO_YOLO_DATASET_DIR: E:\COCO_YOLO

## -- Metric

P is precision.
- It answers: “Of the boxes the model predicted as objects, how many were correct?”
- Higher precision means fewer false positives.

R is recall.
- It answers: “Of the real objects in the dataset, how many did the model find?”
- Higher recall means fewer missed objects.

mAP50 is mean Average Precision at IoU = 0.50.
- A predicted box counts as correct if it overlaps the ground-truth box enough, with IoU at least 0.50.
- This is a relatively forgiving metric.

mAP50-95 is mean Average Precision averaged over IoU thresholds from 0.50 to 0.95 in steps of 0.05.
- This is stricter and more important in practice, because it rewards not just finding the object, but localizing it accurately.

Quick interpretation:
- High P, low R: conservative model, fewer false alarms, but misses objects.
- Low P, high R: aggressive model, finds more objects, but makes more wrong detections.
- mAP50 > mAP50-95 is normal.
- The closer mAP50-95 is to mAP50, the better the box localization quality usually is.

## -- COCO 80 classes
names:
  0: person
  1: bicycle
  2: car
  3: motorcycle
  4: airplane
  5: bus
  6: train
  7: truck
  8: boat
  9: traffic light
  10: fire hydrant
  11: stop sign
  12: parking meter
  13: bench
  14: bird
  15: cat
  16: dog
  17: horse
  18: sheep
  19: cow
  20: elephant
  21: bear
  22: zebra
  23: giraffe
  24: backpack
  25: umbrella
  26: handbag
  27: tie
  28: suitcase
  29: frisbee
  30: skis
  31: snowboard
  32: sports ball
  33: kite
  34: baseball bat
  35: baseball glove
  36: skateboard
  37: surfboard
  38: tennis racket
  39: bottle
  40: wine glass
  41: cup
  42: fork
  43: knife
  44: spoon
  45: bowl
  46: banana
  47: apple
  48: sandwich
  49: orange
  50: broccoli
  51: carrot
  52: hot dog
  53: pizza
  54: donut
  55: cake
  56: chair
  57: couch
  58: potted plant
  59: bed
  60: dining table
  61: toilet
  62: tv
  63: laptop
  64: mouse
  65: remote
  66: keyboard
  67: cell phone
  68: microwave
  69: oven
  70: toaster
  71: sink
  72: refrigerator
  73: book
  74: clock
  75: vase
  76: scissors
  77: teddy bear
  78: hair drier
  79: toothbrush


## -- keypoints

https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/coco-pose.yaml

```
kpt_shape: [17, 3] # number of keypoints, number of dims (2 for x,y or 3 for x,y,visible)
flip_idx: [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]

# Classes
names:
  0: person

kpt_names:
  0:
    - nose
    - left_eye
    - right_eye
    - left_ear
    - right_ear
    - left_shoulder
    - right_shoulder
    - left_elbow
    - right_elbow
    - left_wrist
    - right_wrist
    - left_hip
    - right_hip
    - left_knee
    - right_knee
    - left_ankle
    - right_ankle
```

---

# - Work to Do

## -- Annotation

Build a semi-automatic annotation tool with frontend and backend using the capabilities of YOLOE_grounding_to_yolo.py

Features:
- Allow selecting refer_image, drawing boxes on it, and assigning class_id values (0,1,2...) and names
  - Draw boxes by dragging diagonally
  - Allow adjusting existing boxes by dragging an edge or deleting them
- Automatically annotate a video or image directory using refer_image and its boxes
  - For video, choose fps (default 0.1) and first extract frames into the specified directory
- Allow adding or editing boxes on annotated images
- Allow changing refer_image and rerunning automatic annotation
  - For example, correct an automatically annotated image, set it as refer_image, and annotate again
- Allow automatic annotation of selected images in a directory
  - All by default
  - Select individual images, e.g."1,3,7,8"
  - Select a contiguous image-ID range, e.g."1-1000"

## -- Train
ref: https://docs.ultralytics.com/guides/coco-json-training/#architecture-overview

---

# - SOP (GESTURE) ERROR DETECTION

top references:
- https://github.com/robert80203/EgoPER_official
- https://github.com/assembly-101/assembly101-mistake-detection