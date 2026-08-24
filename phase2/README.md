# WeldVision 2단계 개발 안내

2단계는 RT·VT 전용 YOLOv8 검출 모델, OpenCV 전처리 근거, 특징 분석, 위험도와 규칙 기반 설명을 한 화면에 연결한 로컬 용접 검사 보조 도구입니다.

## 현재 상태

- Gradio 화면에서 RT와 VT 검사 방식을 선택할 수 있습니다.
- 검사 방식에 따라 모델 경로와 기본 신뢰도 기준이 달라집니다.
- RT 클래스: 균열, 기공, 융합 불량, 슬래그 혼입
- VT 클래스: 기공, 융합 불량, 용입 불량, 언더컷
- VT 모델의 학습 중 최고 mAP50은 0.847입니다.

성능과 한계는 [최종 프로젝트 보고서](../docs/final-project-report.md), 실제 화면을 확인하는 순서는 [시연 사용 가이드](../docs/demo-guide.md)에 정리했습니다.

## 실행

의존성을 설치합니다.

```bash
pip install -r phase2/requirements.txt
```

로컬 앱을 실행합니다.

```bash
python phase2/gradio_app.py
```

브라우저에서 `http://127.0.0.1:7860/`을 열고 이미지를 올리기 전에 검사 방식을 선택합니다.

| 검사 방식 | 기본 모델 | 기본 신뢰도 |
|---|---|---:|
| RT | `runs/detect/rt-v4-balanced/weights/best.pt` | 0.10 |
| VT | `runs/detect/vt-v1-balanced/weights/best.pt` | 0.25 |

모델 경로는 화면에서 바꿀 수 있습니다. 사용할 수 있는 모델이 없으면 OpenCV 후보 영역을 표시하지만, 이 결과는 학습된 AI 판정이 아니라 전처리 근거입니다.

## 화면 읽는 순서

1. RT 또는 VT 검사 방식을 선택합니다.
2. 검사 이미지를 올리고 검출을 실행합니다.
3. 원본과 결함 박스에서 위치·클래스·신뢰도를 확인합니다.
4. CLAHE·Black-hat·Gradient·Emboss 화면에서 박스 주변의 명암과 경계를 비교합니다.
5. 특징값, 위험도, 추정 원인과 권장 조치를 함께 확인합니다.

| 화면 | 확인하는 내용 |
|---|---|
| CLAHE | 흐린 영역의 국소 대비 |
| Black-hat | 주변보다 어두운 패턴 |
| Gradient | 경계와 방향성 구조 |
| Emboss | 표면 질감과 요철 패턴 |

전처리 슬라이더는 YOLO를 재학습하거나 모델 정확도를 바꾸지 않습니다. `YOLO confidence`만 화면에 표시할 모델 검출 결과를 직접 바꿉니다.

## YOLO 데이터셋 준비

원본 데이터셋은 Polygon JSON 어노테이션을 사용합니다. `prepare_yolo_dataset.py`는 Polygon 구조와 좌표를 검사한 뒤 결함 영역을 YOLO 박스로 변환하므로 CVAT에서 라벨을 다시 그릴 필요가 없습니다.

파일을 만들지 않고 입력을 검사합니다.

```bash
python phase2/prepare_yolo_dataset.py --source-root "D:/path/to/1.데이터" --dry-run
```

검사 방식별 데이터셋을 생성합니다.

```bash
python phase2/prepare_yolo_dataset.py --source-root "D:/path/to/1.데이터" --output-root "D:/path/to/yolo-vt" --inspection-type VT
```

`--inspection-type`에는 `RT` 또는 `VT`를 지정합니다. 정상 이미지는 빈 라벨 파일을 만들고, 면적이 0인 박스와 선택한 검사 방식에 속하지 않는 클래스는 제외합니다.

## 검증

단위 테스트를 실행합니다.

```bash
python -m unittest discover -s phase2 -p "test_*.py" -v
```

YOLO 모델 없이 OpenCV 처리 경로만 확인합니다.

```bash
python phase2/smoke_test.py --save-dir phase2/demo_outputs
```

Smoke test는 모델 성능이 아니라 비YOLO 처리 경로가 실행되는지만 확인합니다. README의 모델 성능은 Ultralytics validation 결과를 기준으로 작성했습니다.

## 한계

- RT 모델은 아직 파일럿 수준이며 VT보다 성능이 낮습니다.
- VT 언더컷은 다른 VT 클래스보다 Recall이 낮습니다.
- 학습 폴더에서 고른 시연 이미지는 앱 흐름을 확인하는 자료이며 독립 현장 정확도를 증명하지 않습니다.
- 모델 가중치는 Git에 포함하지 않으므로 로컬에서 별도로 연결해야 합니다.
- 이 앱은 검사 보조 프로토타입이며 안전 인증이나 검사자의 최종 판정을 대신하지 않습니다.
