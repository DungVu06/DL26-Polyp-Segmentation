from __future__ import annotations

import hydra
import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from PIL import Image
from transformers import SamModel, SamProcessor

from src.utils.metrics import BinarySegmentationMetrics
from src.utils.seed import seed_everything

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def _tensor_to_pil(image_tensor: torch.Tensor) -> Image.Image:
    img = image_tensor.detach().cpu() * IMAGENET_STD + IMAGENET_MEAN
    img = (img.clamp(0.0, 1.0) * 255.0).byte().permute(1, 2, 0).numpy()
    return Image.fromarray(img)


def _extract_prompt(gt_mask: np.ndarray, mode: str) -> dict[str, object] | None:
    ys, xs = np.where(gt_mask > 0.5)
    if len(xs) == 0:
        return None
    if mode == "box":
        return {"input_boxes": [[[int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]]]}
    if mode == "point":
        return {"input_points": [[[int(xs.mean()), int(ys.mean())]]], "input_labels": [[1]]}
    raise ValueError(f"Unsupported prompt_mode: {mode}. Expected 'box' or 'point'.")


@hydra.main(version_base="1.3", config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    seed_everything(cfg.project.seed)
    resolved_config = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)

    sam_model_name = str(cfg.get("sam_model_name", "facebook/sam-vit-base"))
    prompt_mode = str(cfg.get("prompt_mode", "box"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = SamProcessor.from_pretrained(sam_model_name)
    model = SamModel.from_pretrained(sam_model_name).to(device).eval()

    datamodule = instantiate(cfg.dataset)
    datamodule.setup()
    logger = instantiate(cfg.logger, run_config=resolved_config, _recursive_=False)
    metrics = BinarySegmentationMetrics(threshold=0.5)

    try:
        with torch.no_grad():
            for batch in datamodule.test_dataloader():
                images, masks = batch[0], batch[1]
                if masks.ndim == 3:
                    masks = masks.unsqueeze(1)
                for image_t, mask_t in zip(images, masks):
                    gt_np = mask_t.squeeze(0).cpu().numpy()
                    prompt_kwargs = _extract_prompt(gt_np, prompt_mode)
                    if prompt_kwargs is None:
                        logits = torch.full_like(mask_t, -10.0, dtype=torch.float32)
                    else:
                        pil_img = _tensor_to_pil(image_t)
                        inputs = processor(pil_img, return_tensors="pt", **prompt_kwargs).to(device)
                        outputs = model(**inputs, multimask_output=False)
                        upscaled = processor.image_processor.post_process_masks(
                            outputs.pred_masks.cpu(),
                            inputs["original_sizes"].cpu(),
                            inputs["reshaped_input_sizes"].cpu(),
                            binarize=False,
                        )
                        logits = upscaled[0][:, 0, :, :].float()
                    metrics.update(logits, mask_t.cpu())

        result = metrics.compute()
        logger.log_metrics({f"test/{key}": value for key, value in result.items()})
        print(f"SAM ({sam_model_name}, prompt={prompt_mode}) Test metrics: {result}")
    finally:
        logger.finish()


if __name__ == "__main__":
    main()
