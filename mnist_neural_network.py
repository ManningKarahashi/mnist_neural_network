import torch
import torchvision
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

devNumber = torch.cuda.current_device()
print(f"Current CUDA device number: {devNumber}")

devName = torch.cuda.get_device_name(devNumber)
print(f"CUDA device name: {devName}")

# Create a tensor on CPU
T1 = torch.randn(4,4)
print("CPU Tensor")
print(T1)

# Convert CPU Tensor with pinned memory to CUDA tensor
T2 = T1.to(device)
print("GPU Tensor")
print(T2)

transform = torchvision.transforms.Compose([
            torchvision.transforms.ToTensor(),  # Convert PIL Image to PyTorch Tensor
            torchvision.transforms.Normalize((0.5,), (0.5,)) # Normalize the tensor with mean and std deviation
    ])

train_dataset = torchvision.datasets.MNIST(
    root = './data',         # Directory to store the dataset
    train = True,            # Specify training set
    download = True,         # Download if not already present
    transform = transform    # Apply defined transformations
    )

test_dataset = torchvision.datasets.MNIST(
    root = './data',         # Directory to store the dataset
    train = False,           # Specify test set
    download = True,         # Download if not already present
    transform = transform    # Apply defined transformations
    )

train_loader = torch.utils.data.DataLoader(
    train_dataset,
    batch_size = 64,
    shuffle = True
    )

test_loader = torch.utils.data.DataLoader(
    test_dataset,
    batch_size = 64,
    shuffle = True
    )

# print('Number of training samples:', len(train_dataset))
# print('Number of test samples:', len(test_dataset))
# print('Shape of the images in the training dataset:', train_dataset[0][0].shape)


# Creating a feedforward neural network with 784 input nodes, 128 hidden nodes, 128 hidden nodes, and 10 output nodes
# first 3 layers use ReLU as activation function, last layer uses log_softmax as activation function
# turns into probability distribution)

# Define the neural network architecture
class NeuralNetwork(nn.Module):
    def __init__(self):
        super(NeuralNetwork, self).__init__()
        self.input = nn.Linear(28*28, 128)  # 28x28=784 inputs, outputs 128 activation values as first hidden layer
        self.hidden = nn.Linear(128, 128)     # 128 inputs, outputs 128 activation values as second hidden layer
        self.output = nn.Linear(128, 10)      # 128 inputs, outputs up to 10 activation values as output layer

    def forward(self, x):
        x = x.view(-1, 28*28)             # Flatten the input tensor from 28x28 matrix into a single column vector of length 784
        x = F.relu(self.input(x))           # Apply ReLU activation to first hidden layer
        x = F.relu(self.hidden(x))           # Apply ReLU activation to second hidden layer
        x = F.log_softmax(self.output(x), dim=1)  # Apply log_softmax to output layer
        return x
    
model = NeuralNetwork().to(device) # Move the model to the specified device (GPU or CPU)
cost_function = nn.NLLLoss()  # Negative Log Likelihood
optimizer = optim.Adam(model.parameters(), lr=0.001) # Adam optimizer is an advanced version of gradient descent

epochs = 10 # loop over training set 10 times
for epoch in range(epochs):
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)  # Move data to the specified device (GPU or CPU)
        optimizer.zero_grad()  # Zero the gradients before running the backward pass
        output = model(images)  # Forward pass: compute predicted outputs by passing inputs to the model
        cost = cost_function(output, labels)  # Calculate the cost of this run
        cost.backward()  # Backward pass: compute gradient of the cost with respect to model parameters
        optimizer.step()  # Perform a single optimization step (parameter update)

    print(f"Epoch {epoch+1}/{epochs}, Cost: {cost.item():.4f}")

def view_classify(image, probabilities):
    probabilities = probabilities.cpu().data.numpy().squeeze()  # Move to CPU and convert to numpy array
    fig, (ax1, ax2) = plt.subplots(figsize=(6,9), ncols=2)
    ax1.imshow(image.numpy().squeeze())  # Display the image
    ax1.axis('off')
    ax2.barh(np.arange(10), probabilities)  # Display the probabilities as a horizontal bar chart
    ax2.set_aspect(0.1)
    ax2.set_yticks(np.arange(10))
    ax2.set_yticklabels(np.arange(10))
    ax2.set_title('Class Probability')
    ax2.set_xlim(0, 1.1)
    plt.tight_layout()
    plt.show()

images, _ = next(iter(test_loader))  # Get a batch of test images
for i in range(20):  # Display first 20 images
    image = images[i].unsqueeze(0).to(device) # Add batch dimension and move to device
    with torch.no_grad(): # No need to track gradients for validation
        log_probabilities = model(image)
    probabilities = torch.exp(log_probabilities)  # Convert log probabilities to normal probabilities
    view_classify(images[i].cpu(), probabilities.cpu()) # Move image and probabilities to CPU for visualization

# Evaluate the model on the test dataset
correct = 0
total = 0
with torch.no_grad(): # No need to track gradients for validation
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)  # Move data to the specified device (GPU or CPU)
        outputs = model(images) # Forward pass: compute predicted outputs by passing inputs to the model
        _, predicted = torch.max(outputs.data, 1)  # Get the index of the max log-probability
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

print(f'Accuracy of the network on the 10000 test images: {100 * correct / total:.2f}%')