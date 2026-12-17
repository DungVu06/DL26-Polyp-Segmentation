"""Evaluate SAM without ground-truth prompts; optionally use U-Net boxes."""
from pathlib import Path
import json

import hydra
import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from transformers import SamModel, SamProcessor

from src.utils.drive import ensure_drive_checkpoint
from src.utils.metrics import BinarySegmentationMetrics
from src.utils.seed import seed_everything


DEFAULT_UNET_CHECKPOINT = Path("checkpoints/ut13/best.ckpt")
DEFAULT_UNET_DRIVE_ID = "1yG7usepROWtkqjBA1B6fommFznvdAHud"


def _extract_prompt(gt_mask: np.ndarray, mode: str) -> dict[str, object] | None:
    """Chuyển đổi mask nhị phân thành định dạng prompt (box hoặc point) cho SAM."""
    ys, xs = np.where(gt_mask)
    
    if len(xs) == 0:
        return None
    return {"input_boxes": [[[int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]]]}


@hydra.main(version_base="1.3", config_path="configs", config_name="config")
def main(cfg: DictConfig):
    seed_everything(cfg.project.seed)
    mode = str(cfg.get("sam_mode", "auto"))
    if mode not in {"auto", "unet_box"}:
        raise ValueError("sam_mode must be auto or unet_box")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    unet = None
    dataset_config = OmegaConf.to_container(cfg.dataset, resolve=True)

    if mode == "unet_box":
        checkpoint_override = cfg.get("unet_checkpoint")
        artifact_name = cfg.get("unet_artifact")
        if checkpoint_override:
            checkpoint_path = Path(checkpoint_override)
        elif artifact_name:
            import wandb

            artifact = wandb.Api().artifact(str(artifact_name))
            folder = Path(artifact.download())
            candidates = list(folder.rglob("*.ckpt")) + list(folder.rglob("*.pt"))
            if len(candidates) != 1:
                raise RuntimeError(f"Expected one checkpoint, found {candidates}; pass +unet_checkpoint=...")
            checkpoint_path = candidates[0]
        else:
            checkpoint_path = ensure_drive_checkpoint(DEFAULT_UNET_CHECKPOINT, DEFAULT_UNET_DRIVE_ID)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"U-Net checkpoint not found: {checkpoint_path}. "
                "Download it from the Google Drive folder in README.md or pass +unet_checkpoint=PATH."
            )

        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=not (checkpoint_override or artifact_name))
        saved = checkpoint["config"]
        model_config = dict(saved["model"])
        if "encoder_weights" in model_config:
            model_config["encoder_weights"] = None
        unet = instantiate(OmegaConf.create(model_config)).to(device).eval()
        unet.load_state_dict(checkpoint["model_state_dict"], strict=True)

        runtime_dataset = dict(dataset_config)
        dataset_config.update(saved["dataset"])
        for key in ("root_dir", "split_file", "download", "kaggle_dataset",
                    "batch_size", "num_workers", "persistent_workers", "pin_memory"):
            if key in runtime_dataset:
                dataset_config[key] = runtime_dataset[key]

    data = instantiate(OmegaConf.create(dataset_config))
    data.setup()
    processor = SamProcessor.from_pretrained("facebook/sam-vit-base")
    sam = SamModel.from_pretrained("facebook/sam-vit-base").to(device).eval()

    unet_threshold = float(cfg.get("unet_threshold", 0.5))
    sam_threshold = float(cfg.get("sam_threshold", 0.5))
    if not (0 < unet_threshold < 1 and 0 < sam_threshold < 1):
        raise ValueError("unet_threshold and sam_threshold must be between 0 and 1")

    final_metric = BinarySegmentationMetrics(threshold=sam_threshold)
    baseline_metric = BinarySegmentationMetrics(threshold=unet_threshold)

    grid_size = int(cfg.get("sam_grid_size", 8))
    if grid_size < 1:
        raise ValueError("sam_grid_size must be positive")

    output = Path("outputs") / "sam-auto" / str(cfg.project.run_id)
    output.mkdir(parents=True, exist_ok=True)
    from PIL import Image

    with torch.inference_mode():
        for images, masks, names in data.test_dataloader():
            if unet is not None:
                unet_logits = unet(images.to(device)).cpu()
                baseline_metric.update(unet_logits, masks)

            for index, name in enumerate(names):
                height, width = masks[index].shape[-2:]
                image = Image.open(data.dataset_root / "images" / name).convert("RGB").resize((width, height))

                if mode == "unet_box":
                    predicted = torch.sigmoid(unet_logits[index]).squeeze().numpy() >= unet_threshold
                    prompt = _extract_prompt(predicted, "box")
                    prompts = [prompt] if prompt is not None else []
                else:
                    xs = (np.arange(grid_size) + .5) * width / grid_size
                    ys = (np.arange(grid_size) + .5) * height / grid_size
                    prompts = [{"input_points": [[[float(x), float(y)]]], "input_labels": [[1]]}
                               for y in ys for x in xs]

                best_quality, logits = float("-inf"), torch.full((1, height, width), -100.)
                image_embeddings = None

                for prompt in prompts:
                    inputs = processor(image, return_tensors="pt", **prompt).to(device)
                    if image_embeddings is None:
                        image_embeddings = sam.get_image_embeddings(inputs["pixel_values"])

                    model_inputs = {key: inputs[key] for key in ("input_points", "input_labels", "input_boxes")
                                    if key in inputs}
                    result = sam(image_embeddings=image_embeddings, **model_inputs,
                                 multimask_output=(mode == "auto"))

                    candidates = processor.image_processor.post_process_masks(
                        result.pred_masks.cpu(), inputs["original_sizes"].cpu(),
                        inputs["reshaped_input_sizes"].cpu(), binarize=False)[0].reshape(-1, height, width)

                    qualities = result.iou_scores.cpu().flatten()
                    for candidate, quality in zip(candidates, qualities):
                        if float(quality) > best_quality:
                            best_quality, logits = float(quality), candidate[None]

                final_metric.update(logits, masks[index])
                prediction = torch.sigmoid(logits).squeeze().numpy() >= sam_threshold
                Image.fromarray(prediction.astype(np.uint8)*255).save(output / (Path(name).stem + ".png"))

    result = {"mode": mode, "sam": final_metric.compute(),
              "selection": "highest SAM predicted IoU; no ground-truth selection",
              "image_size": dataset_config["image_size"], "grid_size": grid_size if mode == "auto" else None,
              "unet_threshold": unet_threshold if unet is not None else None,
              "sam_threshold": sam_threshold}
    if unet is not None:
        result["unet_baseline"] = baseline_metric.compute()
    (output / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))

    logger = instantiate(cfg.logger, run_config=OmegaConf.to_container(cfg, resolve=True), _recursive_=False)
    try:
        metrics = {f"test/{key}": value for key, value in result["sam"].items()}
        metrics["test/threshold"] = sam_threshold
        if unet is not None:
            metrics["unet_baseline/threshold"] = unet_threshold
        if "unet_baseline" in result:
            metrics.update({f"unet_baseline/{key}": value
                            for key, value in result["unet_baseline"].items()})
        logger.log_metrics(metrics)
        logger.log_summary(metrics)
    finally:
        logger.finish()

if __name__ == "__main__":
    main()
