from torchvision import transforms
from .clahe import CLAHETransform


def get_transforms(use_clahe=False):

    transform_list = []

    if use_clahe:
        transform_list.append(CLAHETransform())

    transform_list.extend([
        transforms.Resize((224,224)),
        transforms.ToTensor()
    ])

    return transforms.Compose(transform_list)
