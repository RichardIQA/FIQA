import os
# import cv2
from torch.utils import data
from PIL import Image
import pandas as pd
import torch
from torchvision import transforms
import time
import random
import numpy as np
import argparse
import MobileIQA
from utils import performance_fit


def get_random_offsets(num_points=3, max_offset=50):
    """
    Generate random offsets for each point within a specified range.

    Args:
        num_points (int): Number of points to generate offsets for.
        max_offset (int): Maximum absolute value of the offset.

    Returns:
        list: A list containing tuples of (x_offset, y_offset) for each point.
    """
    return [(random.randint(-max_offset, max_offset), random.randint(-max_offset, max_offset)) for _ in
            range(num_points)]


def extract_patches(image, dots, patch_size=(224, 224)):
    C, H, W = image.shape
    ph, pw = patch_size
    base_width, base_height = 600, 800
    scale_w = W / float(base_width)
    scale_h = H / float(base_height)

    adjusted_dots = [(int(x * scale_w), int(y * scale_h)) for x, y in dots]

    offsets = get_random_offsets(num_points=len(adjusted_dots), max_offset=50)
    adjusted_dots_with_offset = [(x + dx, y + dy) for (x, y), (dx, dy) in zip(adjusted_dots, offsets)]

    patches = []
    for x, y in adjusted_dots_with_offset:
        x1 = max(0, min(x, W - pw))
        y1 = max(0, min(y, H - ph))
        x2 = x1 + pw
        y2 = y1 + ph

        patch = image[..., y1:y2, x1:x2]
        patches.append(patch)

    # 确保有3个patches，不足则重复最后一个patch
    while len(patches) < 3:
        patches.append(patches[-1])

    tensor_patches = torch.cat([patch.unsqueeze(0) for patch in patches], dim=0)     # [b,3,c,h,w]

    return tensor_patches

class FIQADataset(data.Dataset):

    def __init__(self, data_dir, filename_path, transform, resize, frames):
        super(FIQADataset, self).__init__()

        dataInfo = pd.read_csv(filename_path)
        self.Image_names = dataInfo['Image_name'].tolist()
        self.resize = resize
        self.videos_dir = data_dir
        self.transform = transform
        self.length = len(self.Image_names)
        self.frames = frames
        self.dots = [(190, 431), (129, 207), (353, 185)]

    def __len__(self):
        return self.length

    def __getitem__(self, idx):

        image_name = str(self.Image_names[idx]) + '.png'
        # Image_score = torch.FloatTensor(np.array(float(self.score[idx])))


        frames_path = os.path.join(self.videos_dir, image_name)
        image = Image.open(frames_path).convert('RGB')
        image = self.transform(image)

        transformed_rs = extract_patches(image, self.dots)

        resize_transform = transforms.Resize((self.resize, self.resize), antialias=True)

        resized_image_tensor = resize_transform(image).unsqueeze(0)

        data = torch.cat([transformed_rs, resized_image_tensor], dim=0)

        return data,  image_name



def main(config):
    device = torch.device("cpu")
    model = MobileIQA.MobileNetV3_Conv_Mamba_all1()

    pretrained_weights_path = config.Model_weights_path
    if pretrained_weights_path:
        model.load_state_dict(torch.load(pretrained_weights_path, map_location=device, weights_only=True), strict=True)
        print(f"成功加载预训练权重: {pretrained_weights_path}")

    model.to(device)
    model.float()

    transformations = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    testset = FIQADataset(config.videos_dir, config.datainfo, transformations, config.resize, config.frames)
    test_loader = torch.utils.data.DataLoader(testset, batch_size=1, shuffle=False, num_workers=config.num_workers)

    with torch.no_grad():
        model.eval()
        session_start_test = time.time()
        y_output = np.zeros([len(testset)])
        names = []

        for i, (video, name) in enumerate(test_loader):
            video = video.to(device)
            # names.append('test/' + name[0])
            names.append(name[0])
            # label[i] = score.item()
            outputs = model(video)
            y_output[i] = outputs.item()

        session_end_test = time.time()
        # val_PLCC, val_SRCC, val_KRCC, val_RMSE = performance_fit(label, y_output)
        # print(
        #     'completed. The result : SRCC: {:.4f}, KRCC: {:.4f}, '
        #     'PLCC: {:.4f}, and RMSE: {:.4f}'.format(val_SRCC, val_KRCC, val_PLCC, val_RMSE))

        data = {
            'Image': names,
            'MOS': y_output
        }

        df = pd.DataFrame(data)
        df.to_csv('results.csv', index=False)
        print(f'CostTime: {session_end_test - session_start_test:.4f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument('--videos_dir', type=str, default='FIQA/val')
    parser.add_argument('--datainfo', type=str, default='data/val.csv')
    parser.add_argument('--frames', type=int, default=3)
    parser.add_argument('--Model_weights_path', type=str, default='MobileIQA_pretrained_40k_20K_attn.pt', help='模型权重路径')
    parser.add_argument('--resize', type=int, default=224)
    parser.add_argument('--num_workers', type=int, default=1)
    config = parser.parse_args()
    main(config)
