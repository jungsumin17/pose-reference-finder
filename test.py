from ultralytics import YOLO
import cv2
import numpy as np
import os
import requests

model = YOLO('yolov8n-pose.pt')

# Unsplash API 키 — .env 파일에서 읽거나 직접 입력
UNSPLASH_KEY = os.environ.get('UNSPLASH_KEY', 'YOUR_UNSPLASH_KEY_HERE')

# 레퍼런스 이미지 미리 분석
print("레퍼런스 이미지 분석 중...")
ref_data = []
ref_folder = 'references'

for filename in os.listdir(ref_folder):
    if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
        img_path = os.path.join(ref_folder, filename)
        img = cv2.imread(img_path)
        result = model.predict(img, verbose=False, conf=0.3)
        if result[0].keypoints is not None and len(result[0].keypoints.xy) > 0:
            kp = result[0].keypoints.xy[0].cpu().numpy()
            if kp.sum() > 0:
                kp_norm = kp / [img.shape[1], img.shape[0]]
                ref_data.append({
                    'path': img_path,
                    'keypoints': kp_norm
                })

print(f"분석 완료! {len(ref_data)}장 로드됨")

def get_similar(current_kp, ref_data, top_n=3):
    scores = []
    for ref in ref_data:
        diff = np.linalg.norm(current_kp - ref['keypoints'])
        scores.append((diff, ref['path']))
    scores.sort()
    return scores[:top_n]

def search_unsplash(query):
    url = "https://api.unsplash.com/search/photos"
    params = {
        'query': query,
        'per_page': 1,
        'client_id': UNSPLASH_KEY
    }
    res = requests.get(url, params=params)
    data = res.json()
    if data['results']:
        img_url = data['results'][0]['urls']['small']
        img_data = requests.get(img_url).content
        img_array = np.frombuffer(img_data, np.uint8)
        return cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    return None

cap = cv2.VideoCapture(0)
unsplash_img = None
frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (1280, 720))
    results = model.predict(frame, verbose=False, conf=0.3)
    annotated = results[0].plot()

    if results[0].keypoints is not None and len(results[0].keypoints.xy) > 0:
        kp = results[0].keypoints.xy[0].cpu().numpy()
        if kp.sum() > 0:
            kp_norm = kp / [frame.shape[1], frame.shape[0]]
            similar = get_similar(kp_norm, ref_data, top_n=3)

            for i, (score, path) in enumerate(similar):
                ref_img = cv2.imread(path)
                ref_img = cv2.resize(ref_img, (200, 200))
                y_offset = i * 210 + 10
                annotated[y_offset:y_offset+200, 1070:1270] = ref_img
                cv2.putText(annotated, f'#{i+1}', (1075, y_offset+15),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

            frame_count += 1
            if frame_count % 30 == 0:
                unsplash_img = search_unsplash('pose reference full body')

            if unsplash_img is not None:
                ub = cv2.resize(unsplash_img, (200, 200))
                annotated[510:710, 10:210] = ub
                cv2.putText(annotated, 'Unsplash', (10, 508),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,0), 1)

    cv2.imshow('Pose Reference Finder', annotated)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
