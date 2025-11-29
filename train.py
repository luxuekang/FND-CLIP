import logging
import torch
import argparse
import yaml
from transformers import ChineseCLIPProcessor, ChineseCLIPModel

# my function
from datasets import build_wefend_trainset, build_wefend_testset
from utils import extract_features, train_model, eval_model
from models import ImageProjector, TextProjector, Classifier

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


def main(args):

    config = load_config(args.config)

    # load dataset
    logging.info("loading dataset...")
    train_dataset = build_wefend_trainset(rebuild=False, num_samples_per_class=config["num_samples_per_class_tr"])
    test_dataset = build_wefend_testset( rebuild=False, num_samples_per_class=config["num_samples_per_class_te"])

    # load clip model
    logging.info("loading Chinese CLIP model...")
    processor = ChineseCLIPProcessor.from_pretrained(config["clip_model_path"], use_fast=True)
    clip_model = ChineseCLIPModel.from_pretrained(config["clip_model_path"]).to(device)
    clip_model.eval()
    logging.info(f"CLIP loaded")

    # feature extract
    logging.info("extracting train_set features...")
    train_image_embeds, train_text_embeds, train_labels = extract_features(train_dataset, clip_model, processor, device=device, batch_size=config["batch_size"])

    logging.info("extracting test_set features...")
    test_image_embeds, test_text_embeds, test_labels = extract_features(test_dataset, clip_model, processor, device=device, batch_size=config["batch_size"])

    # Initialize projector & classifier
    proj_dim = config["proj_dim"]
    image_proj = ImageProjector(input_dim=train_image_embeds.size(-1), hidden_dims=[proj_dim]).to(device)
    text_proj = TextProjector(input_dim=train_text_embeds.size(-1), hidden_dims=[proj_dim]).to(device)

    use_image = config["use_image"]
    input_dim = proj_dim * 2 if use_image else proj_dim     # input_dim reshape
    classifier = Classifier(input_dim=input_dim).to(device)

    # train model
    logging.info("start training...")
    image_proj, text_proj, classifier = train_model(
        image_embeds=train_image_embeds,
        text_embeds=train_text_embeds,
        labels=train_labels,
        image_proj=image_proj,
        text_proj=text_proj,
        classifier=classifier,
        device=device,
        train_batch_size=config["batch_size"],
        epochs=config["epochs"],
        lr=config.get("lr"),
        freeze_image_proj="image_proj" in config.get("freeze_keywords", []),
        freeze_text_proj="text_proj" in config.get("freeze_keywords", []),
        freeze_classifier="classifier" in config.get("freeze_keywords", []),
        use_image=use_image,
    )

    # eval model
    logging.info("start evaluating...")

    accuracy, loss_value, test_preds, test_labels_tensor = eval_model(
        image_proj=image_proj,
        text_proj=text_proj,
        classifier=classifier,
        image_embeds=test_image_embeds,
        text_embeds=test_text_embeds,
        labels=test_labels,
        device=device,
        batch_size=config["batch_size"],
        use_image=use_image,
    )


if __name__ == "__main__":
    try:
        args = parse_args()  # 在这里统一解析命令行参数
        main(args)
    except Exception as e:
        logging.exception(f"程序异常退出: {e}")

