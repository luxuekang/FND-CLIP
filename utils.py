import os
import torch
from PIL import Image
import logging
from datasets import ClipDataset
from torch.utils.data import DataLoader, TensorDataset
from torch.optim import Adam
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

# use clip get embeds
def extract_features(
        dataset,
        clip_model,
        processor,
        device=None,
        batch_size=None
):


    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    clip_model.to(device).eval()

    data_loader = DataLoader(ClipDataset(dataset), batch_size=batch_size, shuffle=False)

    image_embeds_list, text_embeds_list, labels_list = [], [], []

    logging.info("start extracting image & text embedding...")

    for texts, image_paths, labels in tqdm(data_loader, desc="Extracting embeddings"):
        images = [Image.open(p).convert("RGB") for p in image_paths]

        inputs = processor(
            text=texts,
            images=images,
            return_tensors="pt",
            padding=True
        ).to(device)

        with torch.no_grad():
            outputs = clip_model(**inputs)

        image_embeds_list.append(outputs.image_embeds)
        text_embeds_list.append(outputs.text_embeds)
        labels_list.append(labels)

    # 合并
    image_embeds = torch.cat(image_embeds_list, dim=0)
    text_embeds = torch.cat(text_embeds_list, dim=0)
    labels = torch.cat(labels_list).float()

    logging.info(f"finished: image_embeds={image_embeds.shape}, text_embeds={text_embeds.shape}")

    return image_embeds, text_embeds, labels

# train projector & classifier
def train_model(
        image_embeds,
        text_embeds,
        labels,
        image_proj,
        text_proj,
        classifier,
        device="cuda",
        train_batch_size=16,
        epochs=50,
        lr=1e-3,
        freeze_image_proj=False,
        freeze_text_proj=False,
        freeze_classifier=False,
        use_image=True  # 是否使用图像分支
    ):
    """
    训练多模态 MLP 分类模型（可冻结 image/text 分支）

    Args:
        image_embeds: torch.Tensor, 图像特征
        text_embeds: torch.Tensor, 文本特征
        labels: torch.Tensor, 样本标签
        image_proj: MLPProjector, 图像投影层
        text_proj: MLPProjector, 文本投影层
        classifier: MLPClassifier, 分类头
        device: cpu / cuda
        train_batch_size: batch size
        epochs: 训练轮次
        lr: 学习率
        freeze_image_proj/text_proj/classifier: 是否冻结对应模块
        use_image: 是否使用图像分支
    """

    # move to device
    image_proj.to(device)
    text_proj.to(device)
    classifier.to(device)
    image_embeds = image_embeds.to(device)
    text_embeds = text_embeds.to(device)
    labels = labels.to(device).float()

    # 冻结模块
    if freeze_image_proj:
        for p in image_proj.parameters():
            p.requires_grad = False
    if freeze_text_proj:
        for p in text_proj.parameters():
            p.requires_grad = False
    if freeze_classifier:
        for p in classifier.parameters():
            p.requires_grad = False

    # 构建 optimizer
    params_to_update = [p for p in list(image_proj.parameters()) +
                                   list(text_proj.parameters()) +
                                   list(classifier.parameters())
                        if p.requires_grad]
    optimizer = Adam(params_to_update, lr=lr)
    loss_fn = torch.nn.BCEWithLogitsLoss()

    # 构建训练集
    if use_image:
        dataset = TensorDataset(image_embeds, text_embeds, labels)
    else:
        dataset = TensorDataset(text_embeds, labels)
    loader = DataLoader(dataset, batch_size=train_batch_size, shuffle=True)

    # 模块训练模式
    image_proj.train()
    text_proj.train()
    classifier.train()

    logging.info("开始训练...")

    # 训练循环
    for epoch in range(epochs):
        epoch_loss = 0

        for batch in tqdm(loader, desc=f"Epoch {epoch+1}"):
            if use_image:
                batch_img, batch_txt, batch_y = batch
                batch_img = batch_img.to(device)
            else:
                batch_txt, batch_y = batch

            batch_txt = batch_txt.to(device)
            batch_y = batch_y.to(device)

            # forward
            txt_feat = text_proj(batch_txt)
            if use_image:
                img_feat = image_proj(batch_img)
                fused = torch.cat([img_feat, txt_feat], dim=-1)
            else:
                fused = txt_feat

            logits = classifier(fused)
            loss = loss_fn(logits, batch_y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        logging.info(f"[Epoch {epoch+1}] Loss = {epoch_loss/len(loader):.4f}")

    logging.info("training finished！")

    # model weight save
    if use_image:
        save_dir = "checkpoints/use_image"
        os.makedirs(save_dir, exist_ok=True)

        torch.save(image_proj.state_dict(), os.path.join(save_dir, "image_proj.pth"))
        torch.save(text_proj.state_dict(), os.path.join(save_dir, "text_proj.pth"))
        torch.save(classifier.state_dict(), os.path.join(save_dir, "classifier.pth"))

        logging.info(f"模型权重已保存到 {save_dir}")

    else:
        save_dir = "checkpoints/text_only"
        os.makedirs(save_dir, exist_ok=True)

        torch.save(text_proj.state_dict(), os.path.join(save_dir, "text_proj.pth"))
        torch.save(classifier.state_dict(), os.path.join(save_dir, "classifier.pth"))

        logging.info(f"model weight save to {save_dir}")

    return image_proj, text_proj, classifier


def eval_model(
        image_proj,
        text_proj,
        classifier,
        image_embeds,
        text_embeds,
        labels,
        device="cuda",
        batch_size=16,
        use_image=True  # 是否使用图像分支
    ):
    """
        image_embeds → image_proj
        text_embeds → text_proj
        concat → classifier
    """

    image_proj.eval()
    text_proj.eval()
    classifier.eval()

    image_proj.to(device)
    text_proj.to(device)
    classifier.to(device)

    image_embeds = image_embeds.to(device)
    text_embeds = text_embeds.to(device)
    labels = labels.to(device).float()

    # DataLoader
    if use_image:
        test_dataset = TensorDataset(image_embeds, text_embeds, labels)
    else:
        test_dataset = TensorDataset(text_embeds, labels)

    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    criterion = torch.nn.BCEWithLogitsLoss()
    all_preds = []
    total_loss = 0.0
    total_num = len(test_dataset)

    with torch.no_grad():
        for batch in test_loader:
            if use_image:
                batch_img, batch_txt, batch_y = batch
                batch_img = batch_img.to(device)
            else:
                batch_txt, batch_y = batch

            batch_txt = batch_txt.to(device)
            batch_y = batch_y.to(device)

            # forward
            txt_feat = text_proj(batch_txt)
            if use_image:
                img_feat = image_proj(batch_img)
                fused = torch.cat([img_feat, txt_feat], dim=-1)
            else:
                fused = txt_feat

            logits = classifier(fused)
            loss = criterion(logits, batch_y)
            total_loss += loss.item() * batch_txt.size(0)

            preds = torch.sigmoid(logits).cpu()
            all_preds.append(preds)

    # concat results
    all_preds = torch.cat(all_preds, dim=0)
    labels_tensor = labels.cpu()

    # metrics
    loss_value = total_loss / total_num
    pred_labels = (all_preds >= 0.5).long()
    accuracy = (pred_labels == labels_tensor.long()).float().mean().item()

    logging.info(f"evaluation results: Loss: {loss_value:.4f} | Accuracy: {accuracy:.4f}")
    logging.info(f"evaluating finished!")

    return accuracy, loss_value, all_preds, labels_tensor




