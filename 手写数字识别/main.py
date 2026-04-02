import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torch.optim as optim
from torchvision import datasets
from torchvision import transforms
import matplotlib.pyplot as plt
batch_size = 64

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307, ), (0.3801, ))
])

train_dataset = datasets.MNIST(root = './dataset/mnist',
                               train=True,
                               download=True,
                               transform=transform)
train_loader = DataLoader(train_dataset,
                          shuffle=True,
                          batch_size=batch_size)

test_dataset = datasets.MNIST(root = './dataset/mnist',
                              train=False,
                              download=True,
                              transform=transform)
test_loader = DataLoader(test_dataset,
                         shuffle=False,
                         batch_size=batch_size)


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        # 2层卷积足够
        self.conv1 = torch.nn.Conv2d(1, 32, 3, padding=1)
        self.bn1 = torch.nn.BatchNorm2d(32)
        self.conv2 = torch.nn.Conv2d(32, 64, 3, stride=2, padding=1)
        self.bn2 = torch.nn.BatchNorm2d(64)

        # 全局平均池化
        self.global_pool = torch.nn.AdaptiveAvgPool2d((1, 1))

        # 1层全连接足够
        self.fc = torch.nn.Linear(64, 10)
        self.dropout = torch.nn.Dropout(0.3)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))  # 28×28
        x = F.relu(self.bn2(self.conv2(x)))  # 14×14
        x = self.global_pool(x)  # 1×1
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc(x)
        return x




model = Net()
device = torch.device("cuda:0") #用GPU计算
model.to(device) #整个模型的参数和缓存都放到cuda里面

criterion = torch.nn.CrossEntropyLoss() #损失函数
optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.5) #优化器

train_losses = []
test_accuracies = []


def train(epoch):
    running_loss = 0.0
    total_loss = 0.0
    for batch_idx, data in enumerate(train_loader):
        inputs, target = data
        inputs, target = inputs.to(device), target.to(device)
        optimizer.zero_grad()

        outputs = model(inputs)
        loss = criterion(outputs, target)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        total_loss += loss.item()
        if batch_idx % 300 == 299:
            print('[%d,%5d] loss:%.3f' % (epoch + 1, batch_idx + 1, running_loss / 300))
            running_loss = 0.0
    train_losses.append(total_loss / len(train_loader))


def test():
    correct = 0
    total = 0
    with torch.no_grad():
        for data in test_loader:
            images, labels = data
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, dim = 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    test_accuracies.append((100 * correct / total))
    print('Accuracy on test set : %d %%' % (100 * correct / total))

if __name__ == '__main__':
    for epoch in range(10):  # 训练10个epoch
        train(epoch)
        test()  # 每个epoch后测试一次
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(range(1, 11), train_losses, marker = 'o', label = 'Train loss')
    plt.xlabel('Epoch')
    plt.ylabel('loss')
    plt.legend()
    plt.grid(True)

    # 绘制测试准确率曲线
    plt.subplot(1, 2, 2)
    plt.plot(range(1, 11), test_accuracies, marker='s', color='orange', label='Test Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.title('Test Accuracy per Epoch')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()














