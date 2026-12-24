"""
style_a 학습 완료 감지 후 style_b 자동 학습 시작
"""
import os, time, subprocess, sys

OUTPUT_DIR = "<WORK_DIR>/kohya_ss/output_lora"
FINAL_FILE = os.path.join(OUTPUT_DIR, "style_a_v1.safetensors")
NEXT_BAT = "<WORK_DIR>/kohya_ss/train_style_b.bat"
KOHYA_DIR = "<WORK_DIR>/kohya_ss"

print("=== Auto Queue: Waiting for style_a training to complete ===")
print(f"Watching for: {FINAL_FILE}")

while True:
    if os.path.exists(FINAL_FILE):
        # Wait a bit to make sure file is fully written
        size1 = os.path.getsize(FINAL_FILE)
        time.sleep(10)
        size2 = os.path.getsize(FINAL_FILE)
        if size1 == size2:
            print(f"\n[DONE] style_a_v1.safetensors detected! ({size1/1024**2:.0f}MB)")
            print("[START] Launching style_b training...")
            time.sleep(5)  # Brief pause before starting
            subprocess.run(
                ["uv", "run", "python", "sd-scripts/sdxl_train_network.py",
                 "--pretrained_model_name_or_path=<WORK_DIR>\\ComfyUI\\models\\checkpoints\\animagine-xl-4.0-opt.safetensors",
                 "--dataset_config=<WORK_DIR>\\kohya_ss\\style_b_config.toml",
                 "--output_dir=<WORK_DIR>\\kohya_ss\\output_lora",
                 "--output_name=style_b_v1",
                 "--save_model_as=safetensors",
                 "--network_module=networks.lora",
                 "--network_dim=64",
                 "--network_alpha=32",
                 "--optimizer_type=AdamW8bit",
                 "--learning_rate=1e-4",
                 "--unet_lr=1e-4",
                 "--text_encoder_lr=1e-5",
                 "--lr_scheduler=cosine_with_restarts",
                 "--lr_warmup_steps=100",
                 "--max_train_epochs=15",
                 "--save_every_n_epochs=3",
                 "--mixed_precision=bf16",
                 "--save_precision=bf16",
                 "--gradient_checkpointing",
                 "--sdpa",
                 "--cache_latents",
                 "--cache_latents_to_disk",
                 "--log_with=tensorboard",
                 "--logging_dir=<WORK_DIR>\\kohya_ss\\logs",
                 "--seed=42",
                 "--max_data_loader_n_workers=2"],
                cwd=KOHYA_DIR
            )
            print("[COMPLETE] style_b_v1.safetensors saved to output_lora/")
            break
    else:
        # Check progress from epoch files
        files = [f for f in os.listdir(OUTPUT_DIR) if f.startswith("style_a_v1-") and f.endswith(".safetensors")]
        latest = sorted(files)[-1] if files else "none"
        msg = f"[{time.strftime('%H:%M:%S')}] Watching... latest: {latest}\n"
        sys.stdout.write(msg)
        sys.stdout.flush()
        with open("auto_queue.log", "a") as log:
            log.write(msg)
        time.sleep(60)
