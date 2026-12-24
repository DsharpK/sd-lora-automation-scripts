# 스타일 LoRA 학습 절차

> 원본은 2026-04-07에 Claude Code(원본 머리말의 표기: claude-sonnet-4-6)가 작업을 마친 뒤 남긴 텍스트 기록이다.
> 공개용으로 옮기면서 학습 대상 이름, 프롬프트 예시, 개인 PC의 절대 경로를 뺐다. 절차와 수치는 원본 그대로다.

같은 그림체의 이미지 묶음으로 SDXL LoRA를 학습하고(kohya_ss), 그 LoRA로 이미지를 만드는(ComfyUI) 과정을 다음에 그대로 반복할 수 있게 적은 문서다.

## 다시 시작할 때 Claude Code에 건네는 지시문

원본에는 이 절차 전체를 한 번에 시작하는 자연어 지시문이 적혀 있다.

```
<kohya_ss>\train_data\[폴더명] 에 그림체 이미지를 넣었습니다.
이 그림체로 LoRA 학습하고, 학습 완료 후 다음 태그로 이미지 생성해주세요:
[원하는 태그]
```

더 짧게는 다음과 같다.

```
[폴더명] 폴더 이미지로 스타일 LoRA 만들고 [태그]로 이미지 생성해줘
```

## 절차

`<kohya_ss>`와 `<ComfyUI>`는 각 프로그램을 설치한 폴더다.

### 1. 학습 이미지 준비

- 폴더: `<kohya_ss>\train_data\[스타일명]\`
- 수량: 30~50장 이상 권장 (최소 21장, 40장 권장)
- 조건: 같은 그림체, 완성된 채색 이미지, 충분한 해상도
- 형식: JPG, PNG

### 2. WD14 자동 캡션

```bat
cd <kohya_ss>
uv run python sd-scripts/finetune/tag_images_by_wd14_tagger.py ^
  "[이미지 폴더 경로]" ^
  --onnx ^
  --repo_id "SmilingWolf/wd-vit-large-tagger-v3" ^
  --model_dir "<kohya_ss>\wd14_tagger_model\SmilingWolf_wd-vit-large-tagger-v3" ^
  --thresh 0.35 ^
  --batch_size 4
```

이미지마다 같은 이름의 `.txt` 파일이 생긴다.

### 3. 트리거 워드 추가

캡션 파일 맨 앞에 `[스타일명], `을 붙인다.

```python
for txt in folder.glob('*.txt'):
    content = txt.read_text()
    txt.write_text('[스타일명], ' + content)
```

### 4. 데이터셋 폴더 구조

- 경로: `<kohya_ss>\training_data\[스타일명]_dataset\5_[스타일명]\`
- 폴더명 앞의 숫자(5)는 반복 횟수다.
- 이미지와 캡션 `.txt`를 이 폴더에 복사한다.

### 5. 데이터셋 설정 파일

`<kohya_ss>\[스타일명]_config.toml`. 예시는 [`training/configs/example_style_config.toml`](../training/configs/example_style_config.toml)에 있다.

```toml
[general]
enable_bucket = true
caption_extension = ".txt"
shuffle_caption = true
keep_tokens = 1

[[datasets]]
resolution = 1024
batch_size = 1

  [[datasets.subsets]]
  image_dir = "<kohya_ss>/training_data/[스타일명]_dataset/5_[스타일명]"
  class_tokens = "[스타일명]"
  num_repeats = 10
```

### 6. 학습 실행

```bat
cd <kohya_ss>
uv run python sd-scripts/sdxl_train_network.py ^
  --pretrained_model_name_or_path="[베이스 모델 경로]" ^
  --dataset_config="[config.toml 경로]" ^
  --output_dir="<kohya_ss>\output_lora" ^
  --output_name="[스타일명]_v1" ^
  --save_model_as=safetensors ^
  --network_module=networks.lora ^
  --network_dim=32 ^
  --network_alpha=16 ^
  --optimizer_type="AdamW8bit" ^
  --learning_rate=5e-5 ^
  --unet_lr=5e-5 ^
  --text_encoder_lr=5e-6 ^
  --lr_scheduler="cosine_with_restarts" ^
  --lr_warmup_steps=50 ^
  --max_train_epochs=20 ^
  --save_every_n_epochs=5 ^
  --mixed_precision="bf16" ^
  --save_precision="bf16" ^
  --gradient_checkpointing ^
  --sdpa ^
  --cache_latents ^
  --cache_latents_to_disk ^
  --seed=42 ^
  --max_data_loader_n_workers=2
```

- 소요 시간: RTX 3080 Ti 기준 약 4시간 15분 (40장, 20 epoch)
- 체크포인트: 5 epoch마다 저장 (000005, 000010, 000015, 최종)

### 7. LoRA 파일 복사

`<kohya_ss>\output_lora\[스타일명]_v1.safetensors` → `<ComfyUI>\models\loras\`

### 8. ComfyUI에서 생성

- 실행: `python main.py --listen 127.0.0.1 --port 8188`
- HTTP API 또는 워크플로 파일로 생성한다.
- 워크플로 저장 위치: `<ComfyUI>\user\default\workflows\`

### 9. 생성 파라미터 기본값

| 항목 | 값 |
|---|---|
| 해상도 | 832 x 1216 (세로형) |
| Steps | 28 |
| CFG | 7.0 |
| Sampler | euler_ancestral |
| Scheduler | karras |
| LoRA strength | 0.85 (model, clip 동일) |

## 실제 작업 사례 (2026-04-07)

| 항목 | 값 |
|---|---|
| 이미지 수 | 40장 |
| 학습 시간 | 약 4시간 15분 |
| 결과 파일 크기 | 218MB |

## 파라미터 조정 기준

| 상황 | 조정 |
|---|---|
| 이미지가 적을 때 (20~30장) | `num_repeats = 15`, `max_train_epochs = 15` |
| 이미지가 많을 때 (100장 이상) | `num_repeats = 5`, `max_train_epochs = 10` |
| 그림체가 잘 안 나올 때 | LoRA strength를 0.85에서 1.0으로 올린다. 트리거 워드를 프롬프트 맨 앞에 둔다. |
| 과적합 (학습 이미지와 너무 똑같을 때) | `network_dim`을 32에서 16으로 낮춘다. epoch을 줄인다. 중간 체크포인트(000010, 000015)를 써 본다. |
| VRAM 부족 | `batch_size = 1` 유지, `--gradient_checkpointing` 필수, `network_dim = 16` |
