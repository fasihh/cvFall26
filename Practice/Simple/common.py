import cv2
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torchvision import datasets
from torch.utils.data import Dataset
from torchvision.ops import box_iou, batched_nms, nms

IMG = 256  # canvas is IMG x IMG
BG = 10    # label 10 = background, 0-9 are the digits


class SyntheticMNISTDataset(Dataset):
    """Same dataset as in rcnn.ipynb. Digits pasted on a noisy canvas. Index is ignored, every access is random."""
    def __init__(self, root="./data", train=False, canvas_size=(IMG, IMG), max_digits=4, background=False):
        self.mnist = datasets.MNIST(root=root, train=train, download=True)
        self.canvas_size = canvas_size
        self.max_digits = max_digits
        self.digit_size = 28
        self.background = background  # also return empty boxes labelled 10?

    def __len__(self):
        return 10000 if self.mnist.train else 2000

    def _has_overlap(self, bbox, bboxes, threshold=0.1):
        if not bboxes:
            return False
        x1, y1, x2, y2 = bbox
        for bx1, by1, bx2, by2 in bboxes:
            ix1, iy1 = max(x1, bx1), max(y1, by1)
            ix2, iy2 = min(x2, bx2), min(y2, by2)
            iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
            intersection = iw * ih
            area1 = (x2 - x1) * (y2 - y1)
            area2 = (bx2 - bx1) * (by2 - by1)
            union = area1 + area2 - intersection
            if intersection / union > threshold:
                return True
        return False

    def __getitem__(self, idx):
        H, W = self.canvas_size
        canvas = np.random.uniform(0.0, 0.15, (H, W)).astype(np.float32)

        # background clutter lines
        for _ in range(random.randint(2, 5)):
            y = random.randint(0, H - 1)
            canvas[y, :] += np.random.uniform(0.0, 0.1)
            x = random.randint(0, W - 1)
            canvas[:, x] += np.random.uniform(0.0, 0.1)

        boxes, labels = [], []
        num_digits = random.randint(1, self.max_digits)
        attempts = 0

        while len(boxes) < num_digits and attempts < 50:
            attempts += 1
            digit_img, label = self.mnist[random.randint(0, len(self.mnist) - 1)]
            digit_np = np.array(digit_img, dtype=np.float32) / 255.0

            ymin = random.randint(0, H - self.digit_size)
            xmin = random.randint(0, W - self.digit_size)
            ymax, xmax = ymin + self.digit_size, xmin + self.digit_size
            current_box = [xmin, ymin, xmax, ymax]

            if not self._has_overlap(current_box, boxes):
                canvas[ymin:ymax, xmin:xmax] = np.maximum(canvas[ymin:ymax, xmin:xmax], digit_np)
                boxes.append(current_box)
                labels.append(label)

        if not boxes:
            return self.__getitem__(idx)

        if self.background:
            for _ in range(random.randint(0, len(boxes))):
                ymin = random.randint(0, H - self.digit_size)
                xmin = random.randint(0, W - self.digit_size)
                current_box = [xmin, ymin, xmin + self.digit_size, ymin + self.digit_size]
                if not self._has_overlap(current_box, boxes):
                    boxes.append(current_box)
                    labels.append(BG)

        image = torch.tensor(canvas, dtype=torch.float32).unsqueeze(0)  # [1, H, W]
        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32),  # [N, 4] xmin, ymin, xmax, ymax
            "labels": torch.tensor(labels, dtype=torch.long),   # [N]
        }
        return image, target


def selective_search(img: torch.Tensor, max_boxes=300):
    gray = (img[0].numpy() * 255).astype(np.uint8)
    ss = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()
    ss.setBaseImage(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
    ss.switchToSelectiveSearchFast()
    rects = ss.process()[:max_boxes]
    return torch.tensor([[x, y, x + w, y + h] for x, y, w, h in rects], dtype=torch.float32).reshape(-1, 4)


def encode(props: torch.Tensor, gts: torch.Tensor):
    """How to move a proposal onto its ground truth: centre shift (relative to its size) and log size change."""
    pw, ph = props[:, 2] - props[:, 0], props[:, 3] - props[:, 1]
    px, py = props[:, 0] + pw / 2, props[:, 1] + ph / 2
    gw, gh = gts[:, 2] - gts[:, 0], gts[:, 3] - gts[:, 1]
    gx, gy = gts[:, 0] + gw / 2, gts[:, 1] + gh / 2
    return torch.stack([(gx - px) / pw, (gy - py) / ph, torch.log(gw / pw), torch.log(gh / ph)], dim=1)


def decode(props: torch.Tensor, d: torch.Tensor):
    """Inverse of encode: proposals + predicted deltas -> refined boxes."""
    pw, ph = props[:, 2] - props[:, 0], props[:, 3] - props[:, 1]
    px, py = props[:, 0] + pw / 2, props[:, 1] + ph / 2
    cx, cy = px + d[:, 0] * pw, py + d[:, 1] * ph
    w, h = pw * torch.exp(d[:, 2].clamp(max=4)), ph * torch.exp(d[:, 3].clamp(max=4))
    return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=1)


def match(props: torch.Tensor, gt_boxes: torch.Tensor, gt_labels: torch.Tensor, thresh=0.5):
    """Label every proposal: class of its best ground truth if IoU >= thresh, else background."""
    best_iou, best = box_iou(props, gt_boxes).max(dim=1)
    labels = torch.where(best_iou >= thresh, gt_labels[best], torch.tensor(BG))
    return labels, gt_boxes[best]


def sample(labels: torch.Tensor, n=32):
    """Pick n proposals for training, at most 1/4 positives (backgrounds vastly outnumber objects)."""
    pos = torch.where(labels != BG)[0]
    neg = torch.where(labels == BG)[0]
    pos = pos[torch.randperm(len(pos))[: n // 4]]
    neg = neg[torch.randperm(len(neg))[: n - len(pos)]]
    return torch.cat([pos, neg])


def postprocess(boxes: torch.Tensor, probs: torch.Tensor, score_thresh=0.5, nms_thresh=0.3):
    """boxes [N, 4], probs [N, >=10]. Best digit per box, drop weak ones, then per-class NMS."""
    scores, labels = probs[:, :10].max(dim=1)
    keep = scores > score_thresh
    boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
    keep = batched_nms(boxes, scores, labels, nms_thresh)
    return boxes[keep], scores[keep], labels[keep]


def draw(canvas: np.ndarray, box, text: str, color: tuple, top=True):
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 1)
    cv2.putText(canvas, text, (x1, y1 - 4) if top else (x1, y2 + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)


def show(img, gt_boxes, gt_labels, boxes, labels, scores):
    """Ground truth in green (text above), predictions in red (text below)."""
    canvas = cv2.cvtColor((img[0].numpy() * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
    for b, l in zip(gt_boxes, gt_labels):
        draw(canvas, b, str(int(l)), (0, 255, 0))
    for b, l, s in zip(boxes, labels, scores):
        draw(canvas, b, f"{int(l)} {float(s):.2f}", (255, 0, 0), top=False)
    plt.imshow(canvas)
    plt.axis("off")
    plt.show()
