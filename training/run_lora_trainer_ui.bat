@echo off
cd /d <WORK_DIR>\kohya_ss
echo LoRA Trainer UI 시작 중... (http://127.0.0.1:7861)
uv run python lora_trainer_ui.py
pause
