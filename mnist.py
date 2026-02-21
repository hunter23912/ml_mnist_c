from torchvision import datasets, transforms
import numpy as np

def download_mnist():
    transform = transforms.Compose([
        transforms.ToTensor(),
    ])

    train_set = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    test_set = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

    train_images =train_set.data.numpy().astype(np.float32) / 255.0
    train_labels = train_set.targets.numpy().astype(np.float32)

    test_images = test_set.data.numpy().astype(np.float32) / 255.0
    test_labels = test_set.targets.numpy().astype(np.float32)

    train_images.tofile("train_images.mat")
    train_labels.tofile("train_labels.mat")
    test_images.tofile("test_images.mat")
    test_labels.tofile("test_labels.mat")

    print(f"train images shape: {train_images.shape}")
    print(f"train labels shape: {train_labels.shape}")
    print(f"test images shape: {test_images.shape}")
    print(f"test labels shape: {test_labels.shape}")

if __name__ == "__main__":
    download_mnist()
