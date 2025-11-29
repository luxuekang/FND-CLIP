import os
import torch
import yaml
import logging
import argparse
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from transformers import ChineseCLIPProcessor, ChineseCLIPModel

from datasets import build_wefend_testset
from utils import extract_features
from models import ImageProjector, TextProjector, Classifier

os.environ["TOKENIZERS_PARALLELISM"] = "false"

# use device
device = "cuda" if torch.cuda.is_available() else "cpu"
logging.info(f"use device: {device}")

# logging
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file")
    return parser.parse_args()

def load_config(config_path):
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        logging.info(f"Configuration file {config_path} loaded")
        return config
    except Exception as e:
        logging.error(f"error: Configuration file unloaded: {e}")
        raise e

def get_text_features(text_proj, image_proj=None, image_embeds=None, text_embeds=None,
                      use_image=True, batch_size=16, device= device):

    feats = []
    with torch.no_grad():
        for i in range(0, text_embeds.size(0), batch_size):

            batch_txt = text_embeds[i:i + batch_size].to(device)

            if use_image:
                batch_img = image_embeds[i:i + batch_size].to(device)
                _ = image_proj(batch_img)     # 图像分支参与计算（即使不返回）
                txt_feat = text_proj(batch_txt)
            else:
                txt_feat = text_proj(batch_txt)

            feats.append(txt_feat.cpu())

    return torch.cat(feats, dim=0)


from matplotlib.colors import to_rgb

def visualize_tsne(text_feats_text_only, text_feats_use_image, labels, save_dir="outputs/figures"):
    logging.info("running t-SNE visualization...")
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "tsne_compare.png")

    # 合并特征和标签
    combined_feats = torch.cat([text_feats_text_only, text_feats_use_image], dim=0).numpy()
    combined_labels = torch.cat([labels, labels], dim=0).numpy()
    groups = (["Text Only"] * len(text_feats_text_only)) + (["Text + Image"] * len(text_feats_use_image))

    tsne = TSNE(n_components=2, random_state=42)
    X_tsne = tsne.fit_transform(combined_feats)

    # 定义主色
    base_colors = {
        "Text Only": to_rgb("#1f77b4"),   # 蓝色
        "Text + Image": to_rgb("#ff7f0e") # 橙色
    }

    # 绘图
    plt.figure(figsize=(8, 8))
    for name in ["Text Only", "Text + Image"]:
        idx = [i for i, g in enumerate(groups) if g == name]
        base_color = base_colors[name]

        # 根据标签调整颜色深浅
        colors = [
            tuple(c * 0.4 + 0.6 if l==1 else c * 0.8 + 0.2 for c in base_color)
            for l in combined_labels[idx]
        ]
        plt.scatter(X_tsne[idx, 0], X_tsne[idx, 1], label=name, alpha=0.7, c=colors)

    plt.legend()
    plt.title("t-SNE of Text Embeddings: Text Only vs Text + Image (Label Depth)")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    logging.info(f"t-SNE figure saved to {save_path}")


def main(args):

    config = load_config(args.config)

    # model weight path
    use_image_model_paths = {
        "image_proj": "checkpoints/use_image/image_proj.pth",
        "text_proj": "checkpoints/use_image/text_proj.pth",
        "classifier": "checkpoints/use_image/classifier.pth",
    }
    text_only_model_paths = {
        "text_proj": "checkpoints/text_only/text_proj.pth",
        "classifier": "checkpoints/text_only/classifier.pth",
    }


    logging.info("loading dataset...")
    test_dataset = build_wefend_testset(rebuild=False, num_samples_per_class=config["num_samples_per_class_te"])


    logging.info("loading Chinese CLIP model...")
    processor = ChineseCLIPProcessor.from_pretrained(config["clip_model_path"], use_fast=True)
    clip_model = ChineseCLIPModel.from_pretrained(config["clip_model_path"]).to(device)
    clip_model.eval()
    logging.info("CLIP loaded")


    logging.info("extracting test features...")
    test_image_embeds, test_text_embeds, test_labels = extract_features(test_dataset, clip_model, processor, device=device, batch_size=config["batch_size"])


    # Initialize projector & classifier
    proj_dim = config["proj_dim"]

    # use_image
    image_proj_use = ImageProjector(input_dim=test_image_embeds.size(-1), hidden_dims=[proj_dim]).to(device)
    text_proj_use = TextProjector(input_dim=test_text_embeds.size(-1), hidden_dims=[proj_dim]).to(device)
    classifier_use = Classifier(input_dim=proj_dim*2).to(device)

    # text-only
    text_proj_only = TextProjector(input_dim=test_text_embeds.size(-1), hidden_dims=[proj_dim]).to(device)
    classifier_only = Classifier(input_dim=proj_dim).to(device)


    # load model weight
    logging.info("loading model weights...")
    image_proj_use.load_state_dict(torch.load(use_image_model_paths["image_proj"], map_location=device))
    text_proj_use.load_state_dict(torch.load(use_image_model_paths["text_proj"], map_location=device))
    classifier_use.load_state_dict(torch.load(use_image_model_paths["classifier"], map_location=device))

    text_proj_only.load_state_dict(torch.load(text_only_model_paths["text_proj"], map_location=device))
    classifier_only.load_state_dict(torch.load(text_only_model_paths["classifier"], map_location=device))

    # Inference mode
    image_proj_use.eval()
    text_proj_use.eval()
    classifier_use.eval()
    text_proj_only.eval()
    classifier_only.eval()


    # get text_embeds
    logging.info("computing text-only features...")
    text_feats_text_only = get_text_features(
        text_proj_only,
        image_proj=None,
        image_embeds=None,
        text_embeds=test_text_embeds,
        use_image=False,
        batch_size=config["batch_size"],
        device=device
    )

    logging.info("computing text-with-image features...")
    text_feats_use_image = get_text_features(
        text_proj_use,
        image_proj=image_proj_use,
        image_embeds=test_image_embeds,
        text_embeds=test_text_embeds,
        use_image=True,
        batch_size=config["batch_size"],
        device=device
    )

    labels_tensor = test_labels

    # t-SNE visualize
    visualize_tsne(text_feats_text_only, text_feats_use_image, labels_tensor)


if __name__ == "__main__":
    try:
        args = parse_args()
        main(args)
    except Exception as e:
        logging.exception(f"程序异常退出: {e}")
