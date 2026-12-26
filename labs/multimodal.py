"""第 10 课。训练两个小型投影，检查图文检索有没有依赖错误线索。"""

import torch
import torch.nn.functional as F

CAPTIONS = ("红点在左上", "红点在右上", "红点在左下", "红点在右下")
TEST_OFFSET = 3
TEMPERATURE = 0.2


def make_batch(offset):
    """每张图有红、蓝两个通道。蓝色背景按位置编号循环偏移。"""
    images = torch.zeros(4, 2, 8, 8)
    for label in range(4):
        row, col = divmod(label, 2)
        images[label, 0, 4 * row + 1:4 * row + 3, 4 * col + 1:4 * col + 3] = 1
        row, col = divmod((label + offset) % 4, 2)
        images[label, 1, 4 * row:4 * row + 4, 4 * col:4 * col + 4] = 1
    return images


def patch_features(images):
    """按位置保留每个 4×4 块的通道均值，得到 [batch, 8]。"""
    return F.avg_pool2d(images, kernel_size=4, stride=4).flatten(1)


def similarity(features, image_weights, text_weights):
    """四个固定句子分别对应一行可学习向量，相当于独热编码乘投影矩阵。"""
    image = F.normalize(features @ image_weights, dim=1)
    text = F.normalize(text_weights, dim=1)
    return image @ text.T / TEMPERATURE


def contrastive_loss(scores):
    """要求第 i 张图和第 i 句话配对，训练批次内每句话只出现一次。"""
    targets = torch.arange(len(scores))
    return (F.cross_entropy(scores, targets) + F.cross_entropy(scores.T, targets)) / 2


def train(seed, offsets, steps=240):
    """保持相同初始化和优化步数，只改变训练时背景与标签的关系。"""
    if not offsets or any(k not in (0, 1, 2) for k in offsets):
        raise ValueError("训练偏移只能从 0、1、2 中选择，3 留给测试")
    rng = torch.Generator().manual_seed(seed)
    image_weights = torch.randn(8, 8, generator=rng, requires_grad=True)
    text_weights = torch.randn(4, 8, generator=rng, requires_grad=True)
    optimizer = torch.optim.Adam([image_weights, text_weights], lr=0.05)
    batches = [patch_features(make_batch(k)) for k in offsets]
    for step in range(steps):
        features = batches[step % len(batches)]
        loss = contrastive_loss(similarity(features, image_weights, text_weights))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return image_weights.detach(), text_weights.detach()


def predict(weights, offset):
    scores = similarity(patch_features(make_batch(offset)), *weights)
    return scores.argmax(dim=1)


def main():
    torch.set_num_threads(1)
    labels = torch.arange(4)
    blue = (labels + TEST_OFFSET) % 4
    print("偏移 3 的正确文本编号", labels.tolist(), "蓝块位置", blue.tolist())
    print("训练偏移 | 种子 | 偏移0答对 | 偏移3答对 | 偏移3跟随蓝块 | 偏移3预测")
    for offsets in [(0,), (0, 1, 2)]:
        for seed in range(3):
            weights = train(seed, offsets)
            replay = predict(weights, 0)
            result = predict(weights, TEST_OFFSET)
            print(f"{str(offsets):10} {seed:>3}       {(replay == labels).sum().item()}/4"
                  f"         {(result == labels).sum().item()}/4"
                  f"           {(result == blue).sum().item()}/4       {result.tolist()}")


if __name__ == "__main__":
    main()
