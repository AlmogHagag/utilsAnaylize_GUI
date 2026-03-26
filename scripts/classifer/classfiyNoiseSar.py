import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms
from PIL import Image
import os
import math
from torch.utils.data import DataLoader, ConcatDataset, TensorDataset
import numpy as np
from torch.utils.tensorboard import SummaryWriter  # Import TensorBoard

# Initialize TensorBoard writer
writer = SummaryWriter("C:\\Users\\850503\\Documents\\Almog\\navigation\\navIAI\\scripts\\classifer\\log\\")

# Custom dataset for loading images
class ImageQualityDataset(Dataset):
    def __init__(self, image_dir, transform=None):
        self.image_dir = image_dir
        self.transform = transform
        self.image_files = [f for f in os.listdir(image_dir) if f.endswith(('png', 'jpg', 'jpeg'))]

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_path = os.path.join(self.image_dir, self.image_files[idx])
        image = Image.open(img_path)
        # Assuming 'noise' or 'blur' in filename to determine label
        label = 0 if  'noise' in img_path else 1  # 0: noisy, 1: blurry

        if self.transform:
            image = self.transform(image)
            
        return image, label

# Define CNN model
class ImageQualityClassifier(nn.Module):
    def __init__(self):
        super(ImageQualityClassifier, self).__init__()
        
        self.conv_layer = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1),  # input: 3xHxW
            nn.BatchNorm2d(32),
            nn.ReLU(),
            # nn.Dropout(0.25),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            # nn.Dropout(0.25),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.MaxPool2d(kernel_size=2, stride=2)
            
            # nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            # nn.BatchNorm2d(256),
            # nn.ReLU(),
            # nn.Dropout(0.25),
            # nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        self.fc_layer = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 50 * 50, 512),  # Adjust if input image size is different
            nn.BatchNorm1d(512),            # Adding BatchNorm1d after the Linear layer
            nn.ReLU(),
            nn.Dropout(0.5),  # Dropout with 50% probability
            nn.Linear(512, 2)  # Output: 2 classes (0: noisy, 1: blurry)
        )
        
        # Initialize weights using Kaiming normal initialization
        self._initialize_weights()

    def _initialize_weights(self):
        for layer in self.conv_layer:
            if isinstance(layer, nn.Conv2d):
                torch.nn.init.kaiming_normal_(layer.weight, mode='fan_out', nonlinearity='relu')
                if layer.bias is not None:
                    nn.init.constant_(layer.bias, 0)

        for layer in self.fc_layer:
            if isinstance(layer, nn.Linear):
                torch.nn.init.kaiming_normal_(layer.weight, mode='fan_out', nonlinearity='relu')
                nn.init.constant_(layer.bias, 0)           
                
    def forward(self, x):
        x1 = self.conv_layer(x)
        x2 = self.fc_layer(x1)
        return x2

# Custom cross-entropy loss function
def custom_cross_entropy_loss(outputs, labels):
    batch_size = outputs.shape[0]
    num_classes = outputs.shape[1]
    
    # Applying softmax to get probabilities
    softmax_outputs = torch.exp(outputs) / torch.sum(torch.exp(outputs), dim=1, keepdim=True)
    
    # Creating a one-hot encoded target tensor
    one_hot_labels = torch.zeros(batch_size, num_classes)
    one_hot_labels[range(batch_size), labels] = 1
    
    # Calculating cross-entropy loss
    loss = -torch.sum(one_hot_labels.to(device) * torch.log(softmax_outputs)) / batch_size
    return loss

# Training function
def train(model, train_loader, optimizer, device, num_epochs=10):
    model.train()
    criterion = nn.CrossEntropyLoss()  # Using built-in CrossEntropyLoss
    for epoch in range(num_epochs):
        running_loss = 0.0
        correct = 0
        total = 0
        
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            # Forward pass
            outputs = model(images)
            # loss = custom_cross_entropy_loss(outputs, labels)
            loss = criterion(outputs, labels)
            
            # Backward and optimize
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # Clip gradients
            optimizer.step()
            
            # Calculate accuracy
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            running_loss += loss.item()
        
        epoch_loss = running_loss / len(train_loader)
        epoch_acc = 100 * correct / total
        writer.add_scalar("Epoch Loss", epoch_loss, epoch)
        writer.add_scalar("Epoch Accuracy", epoch_acc, epoch)
        
        print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {epoch_loss:.4f}, Accuracy: {epoch_acc:.2f}%')

    writer.flush()  # Flush writer's cache to log all remaining scalars
# Define the testing function
def evaluate(model, test_loader, device):
    model.eval()  # Set model to evaluation mode
    correct = 0
    total = 0
    test_loss = 0.0
    criterion = nn.CrossEntropyLoss()  # Using built-in CrossEntropyLoss

    with torch.no_grad():  # Disable gradient computation for testing
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            
            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)  # Using cross-entropy loss

            test_loss += loss.item()  # Accumulate loss
            _, predicted = torch.max(outputs, 1)  # Get predicted class
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    # Calculate average loss and accuracy
    avg_loss = test_loss / len(test_loader)
    accuracy = 100 * correct / total
    print(f"Test Loss: {avg_loss:.4f}, Test Accuracy: {accuracy:.2f}%")
    return avg_loss, accuracy

# Main script
if __name__ == "__main__":
    path = 'C:\\Users\\850503\\Documents\\Almog\\data\\nav\\save\\SAR\\pathEstim\\4almog\\Ramon\\SAR\\frames\\dataClassifer'
    # Paths to your datasets
    train_dir_noise = 'C:\\Users\\850503\\Documents\\Almog\\data\\nav\\save\\SAR\\pathEstim\\4almog\\Ramon\\SAR\\frames\\dataClassifer\\noise\\'  # E.g., 'data/train/'
    train_dir_good = 'C:\\Users\\850503\\Documents\\Almog\\data\\nav\\save\\SAR\\pathEstim\\4almog\\Ramon\\SAR\\frames\\dataClassifer\\ok\\'  # E.g., 'data/train/'
    

    
    # Transformations (normalization and resizing)
    transform = transforms.Compose([
        transforms.Resize((400, 400)),  # Resize if necessary
        transforms.RandomHorizontalFlip(),
        transforms.RandomAffine(degrees=30, translate=(0.01, 0.01), scale=(0.8, 1.2)),  # Random affine transformation
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5106611], std=[0.18044315])
    ])
    
    # Create dataset and data loader
    train_dataset_noise = ImageQualityDataset(train_dir_noise, transform=transform)
    train_dataset_Ok = ImageQualityDataset(train_dir_good, transform=transform)


    # train_loader_noise = DataLoader(train_dataset_noise, batch_size=8, shuffle=True)
    # train_loader_ok = DataLoader(train_dataset_Ok, batch_size=8, shuffle=True)
    
    # Merge the datasets using ConcatDataset
    merged_dataset = ConcatDataset([train_dataset_noise, train_dataset_Ok])
    
    # Define split sizes
    train_size = int(0.8 * len(merged_dataset))  # 80% for training
    test_size = len(merged_dataset) - train_size  # Remaining 20% for testing
    
    # Split the dataset
    torch.manual_seed(42)
    train_dataset, test_dataset = random_split(merged_dataset, [train_size, test_size])
    
    # Create DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
    # Create a new DataLoader from the merged dataset
    # merged_dataloader = DataLoader(merged_dataset, batch_size=8, shuffle=True)
    
    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Model and Optimizer
    model = ImageQualityClassifier().to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    
    num_epochs=80
    # Train the model
    train(model, train_loader, optimizer, device, num_epochs)
    # Close the TensorBoard writer
    writer.close()
    
    evaluate(model, test_loader, device)
    
    
    checkpoint = {
    'epoch': num_epochs,
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict()
    }
    torch.save(checkpoint, path + "checkpoint.pth")
    
    

    # Create an instance of the model (same architecture as the saved weights)
    model = ImageQualityClassifier()  # Adjust with your model class
    model.load_state_dict(torch.load(path + "checkpoint.pth"))
    model.eval()  # Set to evaluation mode if you're testing or validating
    print("Model weights loaded successfully")


