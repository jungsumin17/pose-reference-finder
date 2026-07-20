# Pose Reference Finder

YOLOv8-Pose 기반 실시간 포즈 레퍼런스 검색 시스템

그림 작업 시 원하는 포즈의 레퍼런스를 찾기 번거로운 문제를 해결하기 위해,
웹캠으로 포즈를 취하면 유사한 레퍼런스 이미지를 자동으로 찾아주는 시스템입니다.

## 주요 기능

- 실시간 웹캠 포즈 감지 (17개 관절 keypoint)
- 스켈레톤 오버레이 시각화
- 로컬 레퍼런스 DB와 유사도 기반 매칭 (상위 3장 표시)
- Unsplash API 연동 온라인 이미지 검색

## 설치

```bash
pip install ultralytics opencv-python numpy requests
```

## 사용법

1. `.env.example`을 복사해서 `.env`로 이름 변경
2. `.env`에 Unsplash API 키 입력
3. `references/` 폴더에 포즈 레퍼런스 이미지 추가 (jpg/png)
4. 실행:

```bash
python test.py
```

- `q` 키로 종료

## 파일 구조

```
pose-reference-finder/
├── test.py           # 메인: 포즈 레퍼런스 파인더 (YOLOv8-Pose)
├── RCNN-test.py      # 실험: Faster R-CNN detection 테스트
├── references/       # 포즈 레퍼런스 이미지 폴더
├── .env.example      # API 키 템플릿
├── .gitignore
└── README.md
```

## 기술 스택

- [YOLOv8](https://github.com/ultralytics/ultralytics) — Pose Estimation
- OpenCV — 영상 처리 및 시각화
- [Unsplash API](https://unsplash.com/developers) — 온라인 이미지 검색
- Faster R-CNN (torchvision) — Object Detection 실험

## 참고 논문

- R-CNN: Girshick et al., CVPR 2014
- Fast R-CNN: Girshick, ICCV 2015
- Faster R-CNN: Ren et al., NeurIPS 2015
- YOLOv1: Redmon et al., CVPR 2016
