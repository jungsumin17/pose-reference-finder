import torch
import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights
from torchvision.utils import draw_bounding_boxes
from PIL import Image
import torchvision.transforms.functional as F
import matplotlib.pyplot as plt
import urllib.request
import os

COCO_CLASSES = [
    '__background__', 'person', 'bicycle', 'car', 'motorcycle', 'airplane',
    'bus', 'train', 'truck', 'boat', 'traffic light', 'fire hydrant',
    'N/A', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog',
    'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe',
    'N/A', 'backpack', 'umbrella', 'N/A', 'N/A', 'handbag', 'tie',
    'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball', 'kite',
    'baseball bat', 'baseball glove', 'skateboard', 'surfboard',
    'tennis racket', 'bottle', 'N/A', 'wine glass', 'cup', 'fork',
    'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange',
    'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair',
    'couch', 'potted plant', 'bed', 'N/A', 'dining table', 'N/A', 'N/A',
    'toilet', 'N/A', 'tv', 'laptop', 'mouse', 'remote', 'keyboard',
    'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator',
    'N/A', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier',
    'toothbrush'
]

img_urls = {
    "street.jpg": "https://ultralytics.com/images/bus.jpg",
    "people.jpg": "https://ultralytics.com/images/zidane.jpg",
}
for fname, url in img_urls.items():
    if not os.path.exists(fname):
        print(f"다운로드 중: {fname}")
        urllib.request.urlretrieve(url, fname)

print("모델 로드 중...")
weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
model = fasterrcnn_resnet50_fpn(weights=weights)
model.eval()

def run_inference(image_path, threshold=0.7):
    img = Image.open(image_path).convert("RGB")
    transform = weights.transforms()
    img_tensor = transform(img)

    with torch.no_grad():
        predictions = model([img_tensor])

    pred = predictions[0]
    boxes  = pred["boxes"]
    labels = pred["labels"]
    scores = pred["scores"]

    keep = scores >= threshold
    boxes  = boxes[keep]
    labels = labels[keep]
    scores = scores[keep]

    print(f"\n[{image_path}] 탐지 결과 (threshold={threshold})")
    print(f"  탐지 수: {len(boxes)}개")
    for i in range(len(boxes)):
        cls = COCO_CLASSES[labels[i].item()]
        sc  = scores[i].item()
        b   = boxes[i].tolist()
        print(f"  [{i+1}] {cls:15s} score={sc:.3f}  box={[round(x,1) for x in b]}")

    img_uint8 = F.to_tensor(img).mul(255).byte()
    label_strs = [f"{COCO_CLASSES[l]} {s:.2f}"
                  for l, s in zip(labels.tolist(), scores.tolist())]
    result = draw_bounding_boxes(img_uint8, boxes, labels=label_strs,
                                  colors="red", width=3, font_size=16)
    return F.to_pil_image(result), len(boxes)

fig, axes = plt.subplots(1, 2, figsize=(18, 8))
for ax, fname in zip(axes, img_urls.keys()):
    result_img, n = run_inference(fname)
    ax.imshow(result_img)
    ax.set_title(f"{fname}  ({n}개 탐지)", fontsize=13)
    ax.axis("off")
    result_img.save(f"result_{fname}")

plt.tight_layout()
plt.savefig("detection_result.png", dpi=150)
plt.show()
print("\n결과 저장 완료: detection_result.png")
