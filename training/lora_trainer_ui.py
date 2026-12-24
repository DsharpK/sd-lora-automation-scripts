"""
LoRA Training WebUI for kohya_ss
워크플로우: 유형선택 → 기본설정 → 폴더스캔 → 메타데이터편집 → 최종점검
"""

import gradio as gr
import subprocess
import threading
import re
import toml
import pandas as pd
from pathlib import Path
from PIL import Image
import shutil
import os
import socket

# ─── 경로 ────────────────────────────────────────────────────────────────────
KOHYA_DIR       = Path("<WORK_DIR>/kohya_ss")
CHECKPOINTS_DIR = Path("<WORK_DIR>/ComfyUI/models/checkpoints")
OUTPUT_DIR      = KOHYA_DIR / "output_lora"
LOGS_DIR        = KOHYA_DIR / "logs"
TRAINING_DATA   = KOHYA_DIR / "training_data"
CONFIG_DIR      = KOHYA_DIR / "config_files"

for d in [OUTPUT_DIR, LOGS_DIR, CONFIG_DIR]:
    d.mkdir(exist_ok=True)

# ─── 모드 상수 ───────────────────────────────────────────────────────────────
STYLE_MODE = "작풍/그림체 학습"
CHAR_MODE  = "캐릭터/의상 학습"

# ─── 프리셋 정의 ─────────────────────────────────────────────────────────────
STYLE_PRESETS = {
    "스타일 표준": dict(
        resolution=1024, batch_size=1, num_repeats=5, caption_ext=".txt",
        network_dim=32, network_alpha=16,
        lr=5e-5, unet_lr=5e-5, te_lr=5e-6,
        scheduler="cosine_with_restarts", warmup_steps=50,
        max_epochs=20, save_every=5, mixed_precision="bf16",
    ),
    "고품질 (느림)": dict(
        resolution=1024, batch_size=1, num_repeats=5, caption_ext=".txt",
        network_dim=64, network_alpha=32,
        lr=4e-5, unet_lr=4e-5, te_lr=4e-6,
        scheduler="cosine_with_restarts", warmup_steps=100,
        max_epochs=30, save_every=5, mixed_precision="bf16",
    ),
    "빠른 테스트": dict(
        resolution=1024, batch_size=1, num_repeats=3, caption_ext=".txt",
        network_dim=16, network_alpha=8,
        lr=5e-5, unet_lr=5e-5, te_lr=5e-6,
        scheduler="cosine", warmup_steps=20,
        max_epochs=10, save_every=5, mixed_precision="bf16",
    ),
}

CHARACTER_PRESETS = {
    "캐릭터 표준": dict(
        resolution=1024, batch_size=1, num_repeats=5, caption_ext=".txt",
        network_dim=32, network_alpha=16,
        lr=5e-5, unet_lr=5e-5, te_lr=5e-6,
        scheduler="cosine_with_restarts", warmup_steps=50,
        max_epochs=20, save_every=5, mixed_precision="bf16",
    ),
    "캐릭터 고품질": dict(
        resolution=1024, batch_size=1, num_repeats=5, caption_ext=".txt",
        network_dim=64, network_alpha=32,
        lr=4e-5, unet_lr=4e-5, te_lr=4e-6,
        scheduler="cosine_with_restarts", warmup_steps=100,
        max_epochs=30, save_every=5, mixed_precision="bf16",
    ),
    "빠른 테스트": dict(
        resolution=1024, batch_size=1, num_repeats=3, caption_ext=".txt",
        network_dim=16, network_alpha=8,
        lr=5e-5, unet_lr=5e-5, te_lr=5e-6,
        scheduler="cosine", warmup_steps=20,
        max_epochs=10, save_every=5, mixed_precision="bf16",
    ),
}

ALL_PRESETS        = {**STYLE_PRESETS, **CHARACTER_PRESETS}
STYLE_PRESET_NAMES = list(STYLE_PRESETS.keys())
CHAR_PRESET_NAMES  = list(CHARACTER_PRESETS.keys())

# ─── 헬퍼 ────────────────────────────────────────────────────────────────────
def list_checkpoints():
    if not CHECKPOINTS_DIR.exists():
        return []
    return sorted([
        f.name for f in CHECKPOINTS_DIR.iterdir()
        if f.suffix in (".safetensors", ".ckpt") and "put_" not in f.name
    ])

def list_training_folders():
    results = []
    if not TRAINING_DATA.exists():
        return results
    for dataset_dir in sorted(TRAINING_DATA.iterdir()):
        if dataset_dir.is_dir():
            for subset in sorted(dataset_dir.iterdir()):
                if subset.is_dir():
                    results.append(str(subset))
    return results

def suggest_output_name(image_dir):
    if not image_dir:
        return ""
    p = Path(image_dir)
    name = p.name
    parts = name.split("_", 1)
    if parts[0].isdigit() and len(parts) > 1:
        name = parts[1]
    return name

# ─── 이미지 스캔 ─────────────────────────────────────────────────────────────
def scan_images(image_dir, mode):
    """폴더 스캔 후 (gallery, style_text, char_text) 반환. 모드에 따라 하나만 채워짐."""
    if not image_dir:
        return [], "", ""

    image_path = Path(image_dir)
    if not image_path.exists():
        return [], "", ""

    thumb_dir = image_path / ".thumbnails"
    thumb_dir.mkdir(exist_ok=True)

    image_files = sorted([
        f for f in image_path.iterdir()
        if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".bmp")
    ])

    gallery_items = []
    text_blocks = []

    for idx, img_file in enumerate(image_files, 1):
        caption_file = img_file.with_suffix(".txt")
        caption = caption_file.read_text(encoding="utf-8").strip() if caption_file.exists() else ""

        thumb_path = str(img_file)
        try:
            thumb_file = thumb_dir / (img_file.stem + "_thumb.jpg")
            if not thumb_file.exists():
                img = Image.open(img_file)
                if img.mode in ("RGBA", "LA", "P"):
                    rgb_img = Image.new("RGB", img.size, (255, 255, 255))
                    rgb_img.paste(img, mask=img.split()[-1] if img.mode == "RGBA" else None)
                    img = rgb_img
                img.thumbnail((300, 300), Image.Resampling.LANCZOS)
                img.save(thumb_file, quality=80, optimize=True)
            thumb_path = str(thumb_file)
        except Exception:
            pass

        gallery_items.append((thumb_path, f"[{idx}] {img_file.name}"))

        if mode == CHAR_MODE:
            block = (
                f"[{idx}] {img_file.name}\n"
                f"기존캡션: {caption}\n"
                f"의상/복장: \n"
                f"아티스트: \n"
                f"추가태그: "
            )
        else:
            block = (
                f"[{idx}] {img_file.name}\n"
                f"기존캡션: {caption}\n"
                f"copyright: \n"
                f"artist: \n"
                f"character: \n"
                f"추가할캡션: "
            )
        text_blocks.append(block)

    full_text = "\n---\n".join(text_blocks)

    if mode == CHAR_MODE:
        return gallery_items, "", full_text
    else:
        return gallery_items, full_text, ""

# ─── 캡션 저장 ────────────────────────────────────────────────────────────────
def save_captions_from_text(image_dir, text_data, mode,
                             char_trigger="", char_hair="", char_eyes="", char_other=""):
    if not image_dir or not text_data or not text_data.strip():
        return "저장 데이터가 없습니다."

    image_path = Path(image_dir)
    if not image_path.exists():
        return "폴더가 존재하지 않습니다."

    saved_count = 0
    error_count = 0

    blocks = text_data.split("---")

    for block in blocks:
        block = block.strip()
        if not block:
            continue

        lines = block.split("\n")
        if not lines:
            continue

        first_line = lines[0].strip()
        match = re.match(r"\[\d+\]\s+(.+?)$", first_line)
        if not match:
            error_count += 1
            continue

        filename = match.group(1).strip()

        if mode == CHAR_MODE:
            existing_caption = ""
            outfit = ""
            artist = ""
            additional = ""

            for line in lines[1:]:
                line = line.strip()
                if line.startswith("기존캡션:"):
                    existing_caption = line.replace("기존캡션:", "").strip()
                elif line.startswith("의상/복장:"):
                    outfit = line.replace("의상/복장:", "").strip()
                elif line.startswith("아티스트:"):
                    artist = line.replace("아티스트:", "").strip()
                elif line.startswith("추가태그:"):
                    additional = line.replace("추가태그:", "").strip()

            # 캡션 조합: 트리거 → 공통특징 → 의상 → 기존캡션 → 아티스트 → 추가
            caption_parts = []
            for val in [char_trigger, char_hair, char_eyes, char_other]:
                if val and val.strip():
                    caption_parts.append(val.strip())
            if outfit:
                caption_parts.append(outfit)
            if existing_caption:
                caption_parts.append(existing_caption)
            if artist:
                caption_parts.append(f"artist: {artist}")
            if additional:
                caption_parts.append(additional)

        else:
            existing_caption = ""
            copyright_tag = ""
            artist_tag = ""
            character_tag = ""
            additional_caption = ""

            for line in lines[1:]:
                line = line.strip()
                if line.startswith("기존캡션:"):
                    existing_caption = line.replace("기존캡션:", "").strip()
                elif line.startswith("copyright:"):
                    copyright_tag = line.replace("copyright:", "").strip()
                elif line.startswith("artist:"):
                    artist_tag = line.replace("artist:", "").strip()
                elif line.startswith("character:"):
                    character_tag = line.replace("character:", "").strip()
                elif line.startswith("추가할캡션:"):
                    additional_caption = line.replace("추가할캡션:", "").strip()

            caption_parts = []
            if existing_caption:
                caption_parts.append(existing_caption)
            meta_tags = []
            if copyright_tag:
                meta_tags.append(f"copyright: {copyright_tag}")
            if artist_tag:
                meta_tags.append(f"artist: {artist_tag}")
            if character_tag:
                meta_tags.append(f"character: {character_tag}")
            caption_parts.extend(meta_tags)
            if additional_caption:
                caption_parts.append(additional_caption)

        final_caption = ", ".join(caption_parts)

        try:
            caption_file = image_path / (Path(filename).stem + ".txt")
            caption_file.write_text(final_caption, encoding="utf-8")
            saved_count += 1
        except Exception:
            error_count += 1

    msg = f"✓ {saved_count}개 이미지의 캡션이 저장되었습니다."
    if error_count > 0:
        msg += f" (오류: {error_count}개)"
    return msg

# ─── 프리셋 적용 ──────────────────────────────────────────────────────────────
def apply_preset(preset_name, mode):
    p = ALL_PRESETS.get(preset_name)
    if p is None:
        src = STYLE_PRESETS if mode == STYLE_MODE else CHARACTER_PRESETS
        p = list(src.values())[0]
    return (
        p["resolution"], p["batch_size"], p["num_repeats"], p["caption_ext"],
        p["network_dim"], p["network_alpha"],
        p["lr"], p["unet_lr"], p["te_lr"],
        p["scheduler"], p["warmup_steps"],
        p["max_epochs"], p["save_every"], p["mixed_precision"],
    )

# ─── 요약 생성 ────────────────────────────────────────────────────────────────
def generate_summary(
    image_dir, model_name, output_name, preset,
    resolution, batch_size, num_repeats, caption_ext,
    network_dim, network_alpha, lr, unet_lr, te_lr,
    scheduler, warmup_steps, max_epochs, save_every, mixed_precision,
    mode,
):
    image_count = 0
    if image_dir and Path(image_dir).exists():
        image_count = len([
            f for f in Path(image_dir).iterdir()
            if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".bmp")
        ])

    keep_tokens = 1 if mode == CHAR_MODE else 2
    mode_label = "캐릭터/의상" if mode == CHAR_MODE else "작풍/그림체"

    return f"""[학습 유형]
  유형: {mode_label}  |  keep_tokens: {keep_tokens}

[기본 설정]
  폴더: {image_dir or "선택안함"}
  이미지 수: {image_count}개
  베이스 모델: {model_name or "선택안함"}
  출력명: {output_name or "입력안함"}
  프리셋: {preset}

[학습 파라미터]
  해상도: {resolution}
  배치 크기: {batch_size}
  Repeats: {num_repeats}
  Network Dim/Alpha: {network_dim}/{network_alpha}
  LR: {lr:.2e} | UNet: {unet_lr:.2e} | TE: {te_lr:.2e}
  스케줄러: {scheduler}
  워밍업 스텝: {warmup_steps}
  최대 에포크: {max_epochs}
  저장 주기: {save_every}
  혼합정밀도: {mixed_precision}""".strip()

# ─── TOML / BAT 생성 ─────────────────────────────────────────────────────────
def build_dataset_config(image_dir, resolution, batch_size, num_repeats, caption_ext, mode):
    image_path = Path(image_dir)
    config_path = CONFIG_DIR / (image_path.parent.name + ".toml")
    keep_tokens = 1 if mode == CHAR_MODE else 2
    config = {
        "general": {
            "enable_bucket": True,
            "caption_extension": caption_ext,
            "shuffle_caption": True,
            "keep_tokens": keep_tokens,
            "bucket_reso_steps": 64,
            "bucket_no_upscale": False,
        },
        "datasets": [{
            "resolution": resolution,
            "batch_size": batch_size,
            "subsets": [{"image_dir": str(image_path), "num_repeats": num_repeats}],
        }],
    }
    with open(config_path, "w", encoding="utf-8") as f:
        toml.dump(config, f)
    return config_path

def build_bat(output_name, model_path, dataset_config,
              network_dim, network_alpha, lr, unet_lr, te_lr,
              scheduler, warmup_steps, max_epochs, save_every, mixed_precision):
    bat_path = KOHYA_DIR / f"train_{output_name}.bat"
    lines = [
        "@echo off",
        f"cd /d {KOHYA_DIR}",
        "",
        "uv run python sd-scripts/sdxl_train_network.py ^",
        f'  --pretrained_model_name_or_path="{model_path}" ^',
        f'  --dataset_config="{dataset_config}" ^',
        f'  --output_dir="{OUTPUT_DIR}" ^',
        f'  --output_name="{output_name}" ^',
        "  --save_model_as=safetensors ^",
        "  --network_module=networks.lora ^",
        f"  --network_dim={network_dim} ^",
        f"  --network_alpha={network_alpha} ^",
        '  --optimizer_type="AdamW8bit" ^',
        f"  --learning_rate={lr:.2e} ^",
        f"  --unet_lr={unet_lr:.2e} ^",
        f"  --text_encoder_lr={te_lr:.2e} ^",
        f'  --lr_scheduler="{scheduler}" ^',
        f"  --lr_warmup_steps={warmup_steps} ^",
        f"  --max_train_epochs={max_epochs} ^",
        f"  --save_every_n_epochs={save_every} ^",
        f'  --mixed_precision="{mixed_precision}" ^',
        f'  --save_precision="{mixed_precision}" ^',
        "  --gradient_checkpointing ^",
        "  --sdpa ^",
        "  --cache_latents ^",
        "  --cache_latents_to_disk ^",
        "  --log_with=tensorboard ^",
        f'  --logging_dir="{LOGS_DIR}" ^',
        "  --seed=42 ^",
        "  --max_data_loader_n_workers=2",
        "",
        "pause",
        "",
    ]
    bat_path.write_text("\r\n".join(lines), encoding="utf-8")
    return bat_path

# ─── 학습 실행 ───────────────────────────────────────────────────────────────
_proc = None
_stop_flag = threading.Event()
_training_output_name = None

def run_training(
    image_dir, model_name, output_name,
    resolution, batch_size, num_repeats, caption_ext,
    network_dim, network_alpha, lr, unet_lr, te_lr,
    scheduler, warmup_steps, max_epochs, save_every, mixed_precision,
    style_metadata, char_metadata,
    mode, char_trigger, char_hair, char_eyes, char_other,
):
    global _proc, _stop_flag, _training_output_name
    _stop_flag.clear()
    _training_output_name = output_name.strip()

    if not image_dir:
        yield "이미지 폴더를 선택해주세요.", gr.update(), gr.update()
        return
    if not model_name:
        yield "모델을 선택해주세요.", gr.update(), gr.update()
        return
    if not output_name.strip():
        yield "출력 파일명을 입력해주세요.", gr.update(), gr.update()
        return

    active_metadata = char_metadata if mode == CHAR_MODE else style_metadata
    if active_metadata and active_metadata.strip():
        try:
            msg = save_captions_from_text(
                image_dir, active_metadata, mode,
                char_trigger, char_hair, char_eyes, char_other,
            )
            yield f"[캡션 저장] {msg}\n학습 시작 중...\n", gr.update(visible=True), gr.update(visible=False)
        except Exception as e:
            yield f"[오류] 캡션 저장 실패: {e}", gr.update(), gr.update()
            return
    else:
        yield "메타데이터 정보가 없습니다.\n", gr.update(visible=True), gr.update(visible=False)

    model_path = str(CHECKPOINTS_DIR / model_name)

    try:
        config_path = build_dataset_config(
            image_dir, resolution, batch_size, num_repeats, caption_ext, mode
        )
        bat_path = build_bat(
            output_name.strip(), model_path, str(config_path),
            network_dim, network_alpha, lr, unet_lr, te_lr,
            scheduler, warmup_steps, max_epochs, save_every, mixed_precision,
        )
    except Exception as e:
        yield f"[오류] 설정 생성 실패: {e}", gr.update(), gr.update()
        return

    yield f"설정 완료 → {bat_path.name}\n학습 시작 중...\n", gr.update(visible=True), gr.update(visible=False)

    cmd = [
        "uv", "run", "python", "sd-scripts/sdxl_train_network.py",
        "--pretrained_model_name_or_path", model_path,
        "--dataset_config", str(config_path),
        "--output_dir", str(OUTPUT_DIR),
        "--output_name", output_name.strip(),
        "--save_model_as", "safetensors",
        "--network_module", "networks.lora",
        f"--network_dim={network_dim}",
        f"--network_alpha={network_alpha}",
        "--optimizer_type", "AdamW8bit",
        f"--learning_rate={lr:.2e}",
        f"--unet_lr={unet_lr:.2e}",
        f"--text_encoder_lr={te_lr:.2e}",
        "--lr_scheduler", scheduler,
        f"--lr_warmup_steps={warmup_steps}",
        f"--max_train_epochs={max_epochs}",
        f"--save_every_n_epochs={save_every}",
        "--mixed_precision", mixed_precision,
        "--save_precision", mixed_precision,
        "--gradient_checkpointing", "--sdpa",
        "--cache_latents", "--cache_latents_to_disk",
        "--log_with", "tensorboard",
        "--logging_dir", str(LOGS_DIR),
        "--seed", "42",
        "--max_data_loader_n_workers", "2",
    ]

    try:
        env = os.environ.copy()
        env['PYTHONIOENCODING'] = 'utf-8'
        _proc = subprocess.Popen(
            cmd, cwd=str(KOHYA_DIR),
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
            env=env,
        )
    except Exception as e:
        yield f"[오류] 프로세스 시작 실패: {e}", gr.update(), gr.update()
        return

    log_lines = []
    for line in _proc.stdout:
        if _stop_flag.is_set():
            _proc.terminate()
            log_lines.append("\n[사용자에 의해 중단됨]")
            break
        line = line.rstrip()
        line = ''.join(ch if ord(ch) >= 32 or ch in '\n\t\r' else '' for ch in line)
        log_lines.append(line)
        yield "\n".join(log_lines[-200:]), gr.update(), gr.update()

    _proc.wait()
    ret = _proc.returncode
    final = "\n".join(log_lines[-200:])
    if ret == 0:
        final += f"\n\n완료: {OUTPUT_DIR / (output_name.strip() + '.safetensors')}"
    else:
        final += f"\n\n종료 코드: {ret}"
    yield final, gr.update(visible=False), gr.update(visible=True)


def find_recent_training_files(output_name):
    files = []
    if LOGS_DIR.exists():
        for f in LOGS_DIR.glob("*"):
            if output_name in str(f):
                files.append(str(f))
    if OUTPUT_DIR.exists():
        for f in OUTPUT_DIR.glob(f"{output_name}*"):
            files.append(str(f))
    return files

def delete_training_files(output_name):
    files = find_recent_training_files(output_name)
    deleted_count = 0
    for file_path in files:
        try:
            file_obj = Path(file_path)
            if file_obj.is_dir():
                shutil.rmtree(file_obj)
            else:
                file_obj.unlink()
            deleted_count += 1
        except Exception:
            pass
    return f"✓ {deleted_count}개 파일이 삭제되었습니다."

def stop_training():
    global _stop_flag, _proc, _training_output_name
    _stop_flag.set()
    if _proc and _proc.poll() is None:
        _proc.terminate()
    return "⚠️ 학습이 중단되었습니다!\n\n생성된 학습 파일을 삭제하시겠습니까?\n(로그, 체크포인트 등)"

# ─── UI ──────────────────────────────────────────────────────────────────────
with gr.Blocks(
    title="LoRA Trainer",
    theme=gr.themes.Soft(),
    css="""
    #training_log { height: 400px !important; overflow-y: auto !important; }
    #training_log textarea { font-family: 'Courier New', monospace; font-size: 13px; resize: none; min-height: 400px !important; }
    #style_metadata textarea { overflow-y: scroll !important; }
    #char_metadata textarea { overflow-y: scroll !important; }
    .gallery-container { overflow-y: auto !important; max-height: 600px !important; }
    html { scroll-behavior: smooth; }
    #stop_message { background-color: #fff3cd !important; border-color: #ffc107 !important; }
    #stop_message textarea { color: #856404; font-weight: bold; }
    .mode-box { border: 2px solid #7c3aed; border-radius: 12px; padding: 16px; margin-bottom: 16px; background: #faf5ff; }
    """,
) as demo:
    gr.Markdown("# LoRA Trainer")

    # ── 학습 유형 선택 (최상단) ──────────────────────────────────────────────
    with gr.Group(elem_classes="mode-box"):
        training_mode = gr.Radio(
            [STYLE_MODE, CHAR_MODE],
            value=STYLE_MODE,
            label="🎨 학습 유형 선택  ─  먼저 무엇을 학습시킬지 선택해주세요",
        )
        mode_desc = gr.Markdown(
            "**작풍/그림체 학습**: copyright·artist 태그를 활용해 특정 작화 스타일을 학습합니다. "
            "같은 아티스트/작화 스타일의 이미지 다수를 사용하세요."
        )

    # ── 탭 ──────────────────────────────────────────────────────────────────
    with gr.Tabs():

        # 탭 1: 기본설정 ─────────────────────────────────────────────────────
        with gr.TabItem("1️⃣ 기본설정"):
            with gr.Column():
                gr.Markdown("## 학습 기본 설정")

                with gr.Row():
                    image_dir = gr.Dropdown(
                        label="학습 이미지 폴더",
                        choices=list_training_folders(),
                        allow_custom_value=True,
                        scale=5,
                    )
                    btn_rf = gr.Button("↺ 새로고침", scale=1)

                custom_path = gr.Textbox(
                    label="직접 경로 입력 (목록에 없을 때)",
                    placeholder="J:/path/to/5_styleName",
                )

                with gr.Row():
                    model_name = gr.Dropdown(
                        label="베이스 모델",
                        choices=list_checkpoints(),
                        value=list_checkpoints()[0] if list_checkpoints() else None,
                        scale=5,
                    )
                    btn_rm = gr.Button("↺ 새로고침", scale=1)

                output_name = gr.Textbox(
                    label="출력 파일명 (확장자 제외)",
                    placeholder="예: myCharacter_v1",
                )

                preset = gr.Radio(
                    STYLE_PRESET_NAMES,
                    value=STYLE_PRESET_NAMES[0],
                    label="프리셋",
                )

                with gr.Accordion("고급 설정 (Manual)", open=False):
                    caption_ext = gr.Radio(
                        [".txt", ".caption"], value=".txt", label="캡션 확장자",
                    )
                    with gr.Row():
                        resolution = gr.Slider(512, 1536, value=1024, step=64, label="해상도")
                        batch_size = gr.Slider(1, 4, value=1, step=1, label="배치 크기")
                        num_repeats = gr.Slider(1, 20, value=5, step=1, label="Repeats")
                    with gr.Row():
                        network_dim = gr.Slider(4, 128, value=32, step=4, label="Network Dim")
                        network_alpha = gr.Slider(1, 64, value=16, step=1, label="Network Alpha")
                    with gr.Row():
                        lr = gr.Number(value=5e-5, label="LR", precision=8)
                        unet_lr = gr.Number(value=5e-5, label="UNet LR", precision=8)
                        te_lr = gr.Number(value=5e-6, label="TE LR", precision=8)
                    with gr.Row():
                        scheduler = gr.Dropdown(
                            ["cosine_with_restarts", "cosine", "linear", "constant", "constant_with_warmup"],
                            value="cosine_with_restarts", label="Scheduler",
                        )
                        warmup_steps = gr.Slider(0, 200, value=50, step=10, label="Warmup Steps")
                    with gr.Row():
                        max_epochs = gr.Slider(5, 100, value=20, step=5, label="Max Epochs")
                        save_every = gr.Slider(1, 20, value=5, step=1, label="Save Every N Epochs")
                        mixed_prec = gr.Radio(["bf16", "fp16", "no"], value="bf16", label="Mixed Precision")

                gr.Markdown("💡 설정 완료 후 **2️⃣ 폴더스캔** 탭으로 이동하세요")

        # 탭 2: 폴더스캔 ─────────────────────────────────────────────────────
        with gr.TabItem("2️⃣ 폴더스캔"):
            with gr.Column():
                gr.Markdown("## 이미지 폴더 스캔 & 썸네일")
                btn_scan = gr.Button("🔍 폴더 스캔", variant="primary", size="lg")
                gallery = gr.Gallery(
                    label="이미지 순번 확인 (번호를 메타데이터와 매칭하세요)",
                    show_label=True, columns=4, rows=5, height="auto",
                )
                gr.Markdown("💡 스캔 완료 후 **3️⃣ 메타데이터편집** 탭으로 이동하세요")

        # 탭 3: 메타데이터편집 ────────────────────────────────────────────────
        with gr.TabItem("3️⃣ 메타데이터편집"):

            # ── 스타일 모드 UI ───────────────────────────────────────────────
            with gr.Group(visible=True) as style_meta_group:
                gr.Markdown("## 스타일 메타데이터 편집")
                gr.Markdown("""
💡 **편집 가이드 (스타일 모드):**
- 각 블록은 `---` 로 구분됩니다
- `[번호] 파일명` 은 수정하지 마세요
- **copyright**: 작품 저작권 (예: original, touhou)
- **artist**: 아티스트 이름 (예: artist_name)
- **character**: 캐릭터명 (예: hoshimachi_suisei)
- **추가할캡션**: 추가 태그/설명
                """)
                style_metadata_text = gr.Textbox(
                    label="메타데이터 (스타일 모드)",
                    placeholder="폴더 스캔 후 여기에 이미지별 메타데이터가 표시됩니다",
                    lines=28, max_lines=28,
                    interactive=True,
                    elem_id="style_metadata",
                )

            # ── 캐릭터 모드 UI ───────────────────────────────────────────────
            with gr.Group(visible=False) as char_meta_group:
                gr.Markdown("## 캐릭터 메타데이터 편집")

                with gr.Accordion("📌 캐릭터 공통 정보 (전체 이미지에 자동 삽입)", open=True):
                    gr.Markdown(
                        "변하지 않는 캐릭터 고유 특징을 입력하세요. "
                        "트리거 키워드가 캡션 맨 앞에 위치하며, 나머지도 순서대로 삽입됩니다."
                    )
                    char_trigger = gr.Textbox(
                        label="트리거 키워드 ★ (캡션 맨 앞에 고정)",
                        placeholder="예: mycharname  ← LoRA를 불러올 키워드",
                    )
                    with gr.Row():
                        char_hair = gr.Textbox(
                            label="머리카락",
                            placeholder="예: long blue hair, twin tails",
                            scale=2,
                        )
                        char_eyes = gr.Textbox(
                            label="눈",
                            placeholder="예: red eyes",
                            scale=1,
                        )
                    char_other = gr.Textbox(
                        label="기타 고정 특징",
                        placeholder="예: pointy ears, x hair ornament, ahoge",
                    )
                    char_preview = gr.Textbox(
                        label="📋 공통 태그 미리보기 (저장 시 모든 이미지 캡션 앞에 삽입됨)",
                        interactive=False,
                        lines=2,
                        value="(아직 입력된 공통 정보 없음)",
                    )

                gr.Markdown("""
💡 **이미지별 편집 가이드 (캐릭터 모드):**
- **의상/복장**: 이 이미지에서 입고 있는 옷 (예: school uniform, casual clothes)
- **아티스트**: 그림을 그린 아티스트 (스타일 분리에 도움, 선택사항)
- **추가태그**: 포즈, 배경, 표정 등 이미지별 추가 태그
- 비워두면 해당 항목은 캡션에서 생략됩니다
                """)
                char_metadata_text = gr.Textbox(
                    label="이미지별 메타데이터 (캐릭터 모드)",
                    placeholder="폴더 스캔 후 여기에 이미지별 데이터가 표시됩니다",
                    lines=28, max_lines=28,
                    interactive=True,
                    elem_id="char_metadata",
                )

            gr.Markdown("💡 메타데이터 편집 완료 후 **4️⃣ 최종점검** 탭으로 이동하세요")

        # 탭 4: 최종점검 ─────────────────────────────────────────────────────
        with gr.TabItem("4️⃣ 최종점검"):
            with gr.Column():
                gr.Markdown("## 🎯 학습 시작 전 최종 점검")

                with gr.Accordion("📋 설정값 요약", open=True):
                    summary_text = gr.Textbox(
                        label="", lines=14, max_lines=14,
                        interactive=False, show_copy_button=True,
                    )

                with gr.Accordion("📝 메타데이터 미리보기", open=True):
                    metadata_preview = gr.Textbox(
                        label="", lines=10, max_lines=10,
                        interactive=False, show_copy_button=True,
                    )

                gr.Markdown("---")

                with gr.Row():
                    btn_refresh_summary = gr.Button("🔄 요약 새로고침", variant="secondary", scale=2)
                    btn_start = gr.Button("▶️ 태그 저장 & 학습 시작", variant="primary", scale=5, size="lg")
                    btn_stop = gr.Button("⏹ 중단", variant="stop", scale=1, visible=False, size="lg")

                gr.Markdown("---")

                stop_message = gr.Textbox(
                    label="", interactive=False, visible=False, elem_id="stop_message",
                )

                with gr.Row(visible=False) as delete_button_row:
                    btn_delete_files = gr.Button("🗑️ 파일 삭제", variant="stop", scale=2)
                    btn_keep_files = gr.Button("💾 파일 보관", variant="secondary", scale=2)

                gr.Markdown("---")

                log_output = gr.Textbox(
                    label="📋 학습 로그",
                    lines=20, max_lines=20,
                    autoscroll=True, interactive=False,
                    elem_id="training_log",
                )

    # ── 공통 outputs 리스트 ───────────────────────────────────────────────────
    advanced_outputs = [
        resolution, batch_size, num_repeats, caption_ext,
        network_dim, network_alpha,
        lr, unet_lr, te_lr,
        scheduler, warmup_steps,
        max_epochs, save_every, mixed_prec,
    ]

    # ── 이벤트 ───────────────────────────────────────────────────────────────

    # 모드 전환
    def on_mode_change(mode):
        is_style = mode == STYLE_MODE
        preset_choices = STYLE_PRESET_NAMES if is_style else CHAR_PRESET_NAMES
        style_desc = (
            "**작풍/그림체 학습**: copyright·artist 태그를 활용해 특정 작화 스타일을 학습합니다. "
            "같은 아티스트/작화 스타일의 이미지 다수를 사용하세요."
        )
        char_desc = (
            "**캐릭터/의상 학습**: 여러 작가가 그린 동일 캐릭터에서 외모·의상·헤어스타일을 학습합니다. "
            "트리거 키워드와 캐릭터 공통 특징을 상단 패널에 입력하고, 이미지별로 의상·아티스트를 기입하세요."
        )
        return (
            gr.update(choices=preset_choices, value=preset_choices[0]),
            gr.update(visible=is_style),
            gr.update(visible=not is_style),
            gr.update(value=style_desc if is_style else char_desc),
        )

    training_mode.change(
        on_mode_change,
        inputs=training_mode,
        outputs=[preset, style_meta_group, char_meta_group, mode_desc],
    )

    # 공통 태그 미리보기 자동 업데이트
    def update_char_preview(trigger, hair, eyes, other):
        parts = [p.strip() for p in [trigger, hair, eyes, other] if p and p.strip()]
        return ", ".join(parts) if parts else "(아직 입력된 공통 정보 없음)"

    for _field in [char_trigger, char_hair, char_eyes, char_other]:
        _field.change(
            update_char_preview,
            inputs=[char_trigger, char_hair, char_eyes, char_other],
            outputs=char_preview,
        )

    # 폴더/모델 새로고침
    btn_rf.click(lambda: gr.update(choices=list_training_folders()), outputs=image_dir)
    btn_rm.click(lambda: gr.update(choices=list_checkpoints()), outputs=model_name)

    # 직접 경로 → 드롭다운
    custom_path.change(lambda x: gr.update(value=x), inputs=custom_path, outputs=image_dir)

    # 폴더 선택 → 출력명 자동 제안
    image_dir.change(suggest_output_name, inputs=image_dir, outputs=output_name)

    # 프리셋 → 고급 설정 반영
    preset.change(apply_preset, inputs=[preset, training_mode], outputs=advanced_outputs)

    # 폴더 스캔 (모드별 텍스트 필드 분기)
    btn_scan.click(
        scan_images,
        inputs=[image_dir, training_mode],
        outputs=[gallery, style_metadata_text, char_metadata_text],
    )

    # 메타데이터 미리보기 동기화
    def sync_meta_preview(style_text, char_text, trigger, hair, eyes, other, mode):
        if mode == CHAR_MODE:
            common_parts = [p.strip() for p in [trigger, hair, eyes, other] if p and p.strip()]
            common_str = ", ".join(common_parts) if common_parts else "(공통 정보 없음)"
            return f"[공통 태그]\n{common_str}\n\n[이미지별]\n{char_text}"
        return style_text

    style_metadata_text.change(
        sync_meta_preview,
        inputs=[style_metadata_text, char_metadata_text,
                char_trigger, char_hair, char_eyes, char_other, training_mode],
        outputs=metadata_preview,
    )
    char_metadata_text.change(
        sync_meta_preview,
        inputs=[style_metadata_text, char_metadata_text,
                char_trigger, char_hair, char_eyes, char_other, training_mode],
        outputs=metadata_preview,
    )

    # 요약 새로고침
    btn_refresh_summary.click(
        generate_summary,
        inputs=[
            image_dir, model_name, output_name, preset,
            resolution, batch_size, num_repeats, caption_ext,
            network_dim, network_alpha, lr, unet_lr, te_lr,
            scheduler, warmup_steps, max_epochs, save_every, mixed_prec,
            training_mode,
        ],
        outputs=summary_text,
    )

    # 학습 시작
    btn_start.click(
        run_training,
        inputs=[
            image_dir, model_name, output_name,
            resolution, batch_size, num_repeats, caption_ext,
            network_dim, network_alpha, lr, unet_lr, te_lr,
            scheduler, warmup_steps, max_epochs, save_every, mixed_prec,
            style_metadata_text, char_metadata_text,
            training_mode, char_trigger, char_hair, char_eyes, char_other,
        ],
        outputs=[log_output, btn_stop, btn_start],
    )

    # 학습 중단
    def handle_stop():
        msg = stop_training()
        return (
            msg,
            gr.update(visible=True),
            gr.update(visible=True),
            gr.update(visible=False),
            gr.update(visible=False),
        )

    btn_stop.click(
        handle_stop,
        outputs=[stop_message, stop_message, delete_button_row, btn_start, btn_stop],
    )

    # 파일 삭제
    def delete_and_reset():
        msg = delete_training_files(_training_output_name or "")
        return msg, gr.update(visible=False), gr.update(visible=True)

    btn_delete_files.click(
        delete_and_reset,
        outputs=[stop_message, delete_button_row, btn_start],
    )

    # 파일 보관
    def keep_and_reset():
        return (
            "✅ 파일을 보관했습니다.",
            gr.update(visible=False),
            gr.update(visible=True),
        )

    btn_keep_files.click(
        keep_and_reset,
        outputs=[stop_message, delete_button_row, btn_start],
    )

if __name__ == "__main__":
    port = int(os.environ.get('GRADIO_SERVER_PORT', 7861))
    while True:
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.bind(('127.0.0.1', port))
            s.close()
            break
        except OSError:
            port += 1
            if port > 7900:
                print("사용 가능한 포트를 찾을 수 없습니다 (7861-7900)")
                exit(1)

    print(f"LoRA Trainer 시작: http://127.0.0.1:{port}")
    demo.launch(server_name="127.0.0.1", server_port=port, share=False, inbrowser=True)
