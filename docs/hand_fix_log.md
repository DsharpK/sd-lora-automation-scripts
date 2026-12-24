# 손 표현 품질 개선과 베이스 모델 교체 기록

> 원본은 2026-04-08 ~ 04-09 작업 뒤 Claude Code(원본 머리말의 표기: claude-opus-4-6)가 남긴 텍스트 기록이다.
> 공개용으로 옮기면서 학습 대상의 이름, 캐릭터 태그, 프롬프트 예시, 워크플로 파일 이름을 뺐다. 시도한 방법, 수치, 결론은 원본 그대로다.

## 배경

학습한 스타일 LoRA(v1)와 Animagine XL 4.0 조합에서 손 품질 문제가 계속 나왔다.

- 손가락이 어색하게 길거나 꼬임
- 손톱이 떨어져 나간 형태
- 손가락이 많거나 모자람
- 전체적으로 부자연스러운 손 모양

커뮤니티 글에서 본 "MeshGraphormer + Impact Pack FaceDetailer" 방법으로 손을 자동 보정하는 파이프라인을 만드는 것이 처음 목표였다.

## 시도한 접근과 결과

### 접근 1. FaceDetailer + hand_yolov8s (손 감지 후 재생성)

- Impact Pack의 FaceDetailer 노드를 워크플로에 추가했다.
- UltralyticsDetectorProvider와 `hand_yolov8s.pt`(YOLO 손 감지 모델)를 썼다.
- 설정: denoise 0.4, bbox_threshold 0.35, bbox_dilation 20
- 결과: 약간 나아졌지만 근본 해결은 아니었다.
- 원인 판단: 베이스 모델 자체의 손 생성 한계.
- 설치 작업: ComfyUI-Impact-Subpack을 받아 requirements를 설치하고, `hand_yolov8s.pt`를 `ComfyUI/models/ultralytics/bbox/`에 두었다.

### 접근 2. MeshGraphormer + Depth ControlNet (3D 손 메시의 깊이맵으로 유도)

- MeshGraphormer는 실사 손 데이터로 학습된 모델이다.
- 애니메이션 그림체의 손에서는 3D 메시가 부정확하게 나왔다.
- 틀린 깊이맵을 ControlNet으로 강제하니 품질이 오히려 떨어졌다.
- 결과: 접근 1보다 나쁨. 바로 폐기.
- 교훈: 방법을 제안하기 전에 그 방법의 적용 대상(실사인지 애니메이션인지)을 먼저 검증해야 한다.

### 접근 3. FaceDetailer 파라미터 조정 (A/B 비교)

- bbox_crop_factor 3.0 → 1.3, cycle 1 → 2 등을 조정했다.
- 같은 시드로 A/B 비교한 결과 거의 차이가 없었다.
- 결론: 파라미터 조정만으로는 베이스 모델의 한계를 넘지 못한다.

### 접근 4. 베이스 모델 교체: Animagine XL 4.0 → NoobAI-XL v1.1 (채택)

- 같은 시드, 같은 프롬프트로 A/B 비교해 손 품질이 나아진 것을 확인했다.
- 기존 LoRA(v1)는 Animagine 기반으로 학습한 것이라 새 모델에서는 스타일 재현도가 떨어졌다.
- 해결: NoobAI-XL 기반으로 LoRA를 다시 학습했다(v2).

## 실행한 작업

1. **NoobAI-XL v1.1 받기.** Hugging Face의 `Laxhar/noobai-XL-1.1`, eps-prediction 변형, 6.7GB.
2. **LoRA 재학습 (v1 → v2).**
   - 학습 데이터: 93장(이미지와 태그 파일, 기존과 같음). `keep_tokens=2`로 캐릭터 태그와 스타일 태그를 보존했다.
   - 디스크에 저장된 latent 캐시(`.npz`)를 지웠다. 베이스 모델을 바꾸면 반드시 필요하다.
   - 설정: network_dim 32, network_alpha 16, AdamW8bit, lr 5e-5, unet_lr 5e-5, text_encoder_lr 5e-6, cosine_with_restarts, 20 epoch, 5 epoch마다 저장, bf16, gradient_checkpointing, sdpa
   - 소요 시간: 약 4시간 50분 (RTX 3080 Ti 12GB)
   - 최종 loss: 0.0838
   - 결과 파일: 218MB. 체크포인트는 epoch 5, 10, 15, 20.
3. **VRAM 충돌.** ComfyUI와 학습을 동시에 돌리자 VRAM 경쟁으로 1 step이 23초가 걸렸다(정상은 1.78초). ComfyUI를 끄고 학습만 실행해 해결했다.
4. **시험 생성 8장.** NoobAI-XL과 v2 LoRA로 포즈와 상황을 바꿔 가며 생성했다.
   - 손 품질: 이전보다 확실히 나아짐. 엄지 위치 등 일부 문제는 남음.
   - 스타일 재현도: 양호. 캐릭터 태그도 정상 동작.
5. **워크플로 갱신.**
   - 체크포인트와 LoRA를 새 것으로 바꾸고, 네거티브 프롬프트를 NoobAI-XL에 맞게 짧게 줄였다. FaceDetailer 손 보정(hand_yolov8s, denoise 0.4)은 유지했다.
   - 같은 구성에 ImpactWildcardEncode 노드를 넣어, 생성할 때마다 포즈·의상·장소·표정·앵글 조합이 무작위로 바뀌는 판을 따로 만들었다.

## 쓰인 스크립트

아래 스크립트는 이 공개본에 넣지 않았다. 어떤 접근에 어떤 스크립트를 썼는지만 남긴다.

| 접근 | 스크립트 |
|---|---|
| 2 | `run_handfix_v2.py` |
| 3 | `run_handfix_v3_test.py`, `run_handfix_v3_test2.py`, `run_ab_compare.py` |
| 4 | `run_model_compare.py`, `run_lora_compat.py`, `run_v2_test.py` |

쓰인 커스텀 노드는 ComfyUI-Impact-Pack(FaceDetailer 등)과 ComfyUI-Impact-Subpack(UltralyticsDetectorProvider)이다.

## NoobAI-XL을 쓸 때의 메모

- 네거티브 프롬프트는 짧게 쓴다. 기록은 긴 네거티브가 오히려 역효과였다고 적고 있다.
  권장: `bad anatomy, poorly drawn hands, extra fingers, missing fingers, deformed hands, text, watermark, speech bubble, japanese text`
- 글자와 말풍선을 자주 만들기 때문에 네거티브에 `speech bubble, text, japanese text`를 넣는다.
- FaceDetailer 손 보정의 denoise는 0.35~0.45 범위. 너무 높으면 손 영역이 주변과 어긋난다.
- `cache_latents_to_disk`를 쓰면 `.npz` 캐시가 모델마다 다르다. 베이스 모델을 바꿀 때 지운다.
- VRAM 12GB에서는 ComfyUI와 학습을 동시에 돌리지 않는다.

## 와일드카드 프롬프트

ImpactWildcardEncode 노드는 `{}` 안에서 `|`로 나눈 항목 가운데 하나를 무작위로 고른다.

```
{standing|sitting|walking}   → 매번 하나를 고른다
{tag_a|tag_b|}               → tag_a, tag_b, 빈 값 가운데 하나
```

- 문자열 결합: StringConcatenate로 고정 프롬프트와 와일드카드 결과를 잇는다.
- 조건 결합: ConditioningCombine으로 두 프롬프트를 CONDITIONING 단계에서 합친다.
- 모드: `populate`는 실행 전에 와일드카드를 풀어 보여주고, `fixed`는 이미 풀린 값을 그대로 쓰며, `reproduce`는 시드 기준으로 같은 결과를 다시 만든다.
