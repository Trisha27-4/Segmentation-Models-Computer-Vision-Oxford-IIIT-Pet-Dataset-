import random
from scipy.ndimage import gaussian_filter, map_coordinates
import os 
from PIL import Image, ImageEnhance
import numpy as np
import random
from scipy.ndimage import gaussian_filter, map_coordinates
from torchvision.transforms.functional import center_crop, resize, pil_to_tensor, normalize
from torchvision import transforms



def rand_rotate(img, angle=None):
    if angle is None:
        angle = random.uniform(-90, 90)

    return img.rotate(angle), angle

def rand_flip(image, flip_type=None):
    if flip_type is None:
        flip_type = random.choice(["horizontal", "vertical", "both", "none"])

    if flip_type == "horizontal":
        image = image.transpose(Image.FLIP_LEFT_RIGHT)
    elif flip_type == "vertical":
        image = image.transpose(Image.FLIP_TOP_BOTTOM)
    elif flip_type == "both":
        image = image.transpose(Image.FLIP_LEFT_RIGHT)
        image = image.transpose(Image.FLIP_TOP_BOTTOM)
    return image, flip_type

def elastic_transform(image, alpha=None, sigma=None, alpha_range=(30, 80), sigma_range=(4, 10)):
    image = image.convert("RGB")  # Ensure the image is in RGB mode
    img_array = np.array(image)

    # Randomly select alpha and sigma
    if alpha is None:
        alpha = random.uniform(*alpha_range)
    if sigma is None:
        sigma = random.uniform(*sigma_range)

    # Generate random displacement fields
    shape = img_array.shape[:2]  # Get image height and width
    dx = np.random.uniform(-1, 1, shape) * alpha
    dy = np.random.uniform(-1, 1, shape) * alpha

    # Smooth the displacement fields with a Gaussian filter
    dx = gaussian_filter(dx, sigma=sigma, mode="constant", cval=0)
    dy = gaussian_filter(dy, sigma=sigma, mode="constant", cval=0)

    # Generate meshgrid coordinates
    x, y = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
    map_x = (x + dx).clip(0, shape[1] - 1).astype(np.float32)
    map_y = (y + dy).clip(0, shape[0] - 1).astype(np.float32)

    # Apply elastic transformation using interpolation
    transformed = np.zeros_like(img_array)
    for i in range(3):  # Apply transformation to each RGB channel
        transformed[..., i] = map_coordinates(img_array[..., i], [map_y, map_x], order=1, mode="reflect")

    return Image.fromarray(transformed), alpha, sigma

def translate(image, shift:list=None, max_shift=30, ):
    if shift==None:
        dx = random.randint(-max_shift, max_shift)
        dy = random.randint(-max_shift, max_shift)
        shift = (dx, dy)
    width, height = image.size
    translation_matrix = (1, 0, shift[0], 0, 1, shift[1])
    translated_image = image.transform((width, height), Image.AFFINE, translation_matrix, resample=Image.BICUBIC)

    return translated_image, shift

def color_augmentation(img, brightness_range=(0.7, 1.3), contrast_range=(0.7, 1.3),
                         saturation_range=(0.7, 1.3), hue_range=(-0.1, 0.1)):

    brightness_factor = random.uniform(*brightness_range)
    contrast_factor = random.uniform(*contrast_range)
    saturation_factor = random.uniform(*saturation_range)
    hue_shift = int(random.uniform(*hue_range) * 255)

    params = [brightness_factor, contrast_factor, saturation_factor, hue_shift]
    img = img.convert("RGB")
    new_image = ImageEnhance.Brightness(img).enhance(params[0])
    new_image = ImageEnhance.Contrast(new_image).enhance(params[1])
    new_image = ImageEnhance.Color(new_image).enhance(params[2])
    new_image = new_image.convert("HSV")  # Convert to HSV color space
    np_img = np.array(new_image, dtype=np.uint8)
    np_img[..., 0] = (np_img[..., 0] + params[3]) % 255  # Shift hue and wrap around
    new_image = Image.fromarray(np_img, "HSV").convert("RGB")
    return new_image

def add_salt_and_pepper_noise(image, amount=0.02):
    """Adds salt and pepper noise to an image."""
    img_array = np.array(image)
    num_pixels = int(amount * img_array.size)

    for _ in range(num_pixels):
        x = random.randint(0, img_array.shape[0] - 1)
        y = random.randint(0, img_array.shape[1] - 1)
        if len(img_array.shape) == 3:  # Color image
            img_array[x, y] = random.choice([(0, 0, 0), (255, 255, 255)])
        else:  # Grayscale image
            img_array[x, y] = random.choice([0, 255])

    return Image.fromarray(img_array)

def add_gaussian_noise(image, mean=0, std=25):
    """Adds Gaussian noise to an image."""
    img_array = np.array(image).astype(np.float32)
    noise = np.random.normal(mean, std, img_array.shape)
    noisy_img = np.clip(img_array + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(noisy_img)

def delete_information(image, num_patches=10, patch_size=20):
    """Deletes random patches in the image by replacing them with black boxes."""
    img_array = np.array(image)
    for _ in range(num_patches):
        x = random.randint(0, img_array.shape[0] - patch_size)
        y = random.randint(0, img_array.shape[1] - patch_size)
        img_array[x:x+patch_size, y:y+patch_size] = 0  # Black patch

    return Image.fromarray(img_array)

def noise_injection(image):
    ## salt and pepper, gaussian, information_deletion, mixing_images
    noise_type = random.choice(["salt-pepper", "gaussian", "info-del", "none"])

    if noise_type=="salt-pepper":
        image = add_salt_and_pepper_noise(image)
    elif noise_type=="gaussian":
        image = add_gaussian_noise(image)
    elif noise_type=="info-del":
        image = delete_information(image)
    return image


def transformation(img, label=None):
    new_image, shift = translate(img)
    new_image, angle = rand_rotate(img)
    new_image, flip = rand_flip(new_image)
    new_image, alpha, sigma = elastic_transform(new_image)
    new_image = color_augmentation(new_image)
    new_image = noise_injection(new_image)

    if label is None:
        return new_image
    else:
        new_label, _ = translate(img, shift)
        new_label, _ = rand_rotate(label, angle)
        new_label, _ = rand_flip(new_label, flip)
        new_label, _, _ = elastic_transform(new_label)

        return new_image, new_label



## generate
def generate_image(img_name, root_dir, augmented_copies=3):
    image_name = img_name.split(".")[0]
    image_path = os.path.join(root_dir, "color", image_name+".jpg")
    label_path = os.path.join(root_dir, "label", image_name+".png")

    image = Image.open(image_path)
    image = image.resize((INPUT_IMAGE_HEIGHT, INPUT_IMAGE_WIDTH))

    label = Image.open(label_path)
    label = label.resize((INPUT_IMAGE_HEIGHT, INPUT_IMAGE_WIDTH))

    for i in range(augmented_copies):
        new_image, new_label = transformation(image, label)
        new_image.save(image_path+'_augmented'+str(i)+'.png')
        new_label.save(label_path+'_augmented'+str(i)+'.png')
        
        
IMAGE_HEIGHT, IMAGE_WIDTH = 64, 64
class Dataset:
    def __init__(self, image_paths, mask_paths, test=None):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.test = test

    def transform_image(self, image):
        image = image.resize((IMAGE_HEIGHT, IMAGE_WIDTH), Image.Resampling.LANCZOS)
        image = transforms.functional.pil_to_tensor(image)  # uint8 [0,255]
        image = image.float() / 255.0  # Normalize to [0,1]
        return image

    def transform_mask(self, mask):
        mask = mask.resize((IMAGE_HEIGHT, IMAGE_WIDTH), Image.Resampling.NEAREST)  # Use NEAREST for masks
        mask = transforms.functional.pil_to_tensor(mask)  # Still grayscale, shape: (H, W)
        mask = mask.float() / 255.0  # Convert to LongTensor
        return mask

    def __getitem__(self, index):
        image = Image.open(self.image_paths[index]).convert("RGB")

        if self.test is None:
            mask = Image.open(self.mask_paths[index]).convert("RGB")
            image = self.transform_image(image)
            mask = self.transform_mask(mask)
            return image, mask
        else:
            image = self.transform_image(image)
            return image

    def __len__(self):
        return len(self.image_paths)



INPUT_IMAGE_HEIGHT = 224
INPUT_IMAGE_WIDTH = 224
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
class CLIP_Dataset:
    def __init__(self, image_paths, mask_paths, test=None):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.test = test


    def transform_image(self, image):
        image = resize(image, INPUT_IMAGE_HEIGHT, interpolation=Image.BICUBIC, antialias=True)
        image = center_crop(image, (INPUT_IMAGE_HEIGHT, INPUT_IMAGE_WIDTH))
        image = pil_to_tensor(image).float() / 255.0  # [0,1] float
        image = normalize(image, mean=CLIP_MEAN, std=CLIP_STD)
        return image

    def transform_mask(self, mask):
        mask = resize(mask, INPUT_IMAGE_HEIGHT, interpolation=Image.NEAREST)
        mask = center_crop(mask, (INPUT_IMAGE_HEIGHT, INPUT_IMAGE_WIDTH))
        mask = pil_to_tensor(mask).float() / 255.0  # Scale to [0,1]
        return mask

    def __getitem__(self, index):
        image = Image.open(self.image_paths[index]).convert("RGB")

        if self.test is None:
            mask = Image.open(self.mask_paths[index]).convert("RGB")
            image = self.transform_image(image)
            mask = self.transform_mask(mask)
            return image, mask
        else:
            image = self.transform_image(image)
            return image

    def __len__(self):
        return len(self.image_paths)

from torch.utils.data import Dataset
from PIL import Image
import torch
import random
import numpy as np

class PointSegmentationDataset(Dataset):
    def __init__(self, image_paths, label_paths, transform=None):
        assert len(image_paths) == len(label_paths), "Image and label lists must be the same length."
        self.image_paths = image_paths
        self.label_paths = label_paths
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        mask_path = self.label_paths[idx]

        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("RGB")

        if self.transform:
            image = self.transform(image)
            mask = self.transform(mask)

        # Get (x, y) of a foreground point
        mask_np = mask.squeeze().numpy()  # shape: [D, H, W]
        non_zero_points = np.argwhere(mask_np > 0)

        if non_zero_points.size == 0:
            d, h, w = mask_np.shape
            point = (w // 2, h // 2, d // 2)  # fallback to center
        else:
            z, y, x = random.choice(non_zero_points.tolist())  # z = depth
            point = (x, y, z)  # Return as (x, y, z)
        return image, torch.tensor(point), mask
