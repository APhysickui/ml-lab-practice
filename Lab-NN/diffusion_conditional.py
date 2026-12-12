import os
import pickle
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt

from utils.scheduler import exponential_decay
from utils.data_processor import create_flower_dataloaders


# Set random seed for reproducibility
np.random.seed(0)
torch.manual_seed(0)

# Basic settings
data_root = "./flowers"  # Path to the dataset root directory
smoke_root = "./experiments/conditional_mac_smoke"
model_save_path = os.path.join(smoke_root, "model", "Bestmodel_diffusion_conditional.pkl")
vis_root = os.path.join(smoke_root, "vis", "conditional")

# Hyperparameters (adjustable)
batch_size = 16  # Batch size for training and validation
num_epochs = 2  # Verify the training and sampling paths before a longer run.
img_channel = 3
img_width, img_height = 24, 24

device = "cuda" if torch.cuda.is_available() else "mps" if torch.mps.is_available() else "cpu"
print(f"using device {device}")

# Diffusion process settings (adjustable)
num_steps = 300  # Number of steps in the diffusion process
beta_min = 1e-4  # Minimum value of the beta schedule
beta_max = 5e-2  # Maximum value of the beta schedule

# Initialize diffusion parameters
# These parameters define the noise schedule and are crucial for the forward/reverse process
betas = torch.linspace(-6, 6, num_steps, device=device) # Linearly spaced values for noise schedule
betas = torch.sigmoid(betas) * (beta_max - beta_min) + beta_min  # Scale sigmoid outputs
alphas = 1 - betas  # Compute alpha values from beta
alphas_sqrt = torch.sqrt(alphas)  # Square root of alphas
alphas_bar = torch.cumprod(alphas, 0)  # Cumulative product of alphas over steps
alphas_bar_sqrt = torch.sqrt(alphas_bar)  # Square root of cumulative alphas
one_minus_alphas_bar_sqrt = torch.sqrt(1 - alphas_bar)  # Square root of 1 - cumulative alphas


# Define the diffusion model
class Diffuser(nn.Module):
    def __init__(self, n_steps, num_classes, img_channels=3):
        """
        Initialize a diffusion model. The model predicts the added noise at each time step.

        Args:
          - n_steps (int): Number of diffusion steps (t).
          - num_classes (int): Number of flower categories.
          - img_channels (int): Number of image channels (e.g., 3 for RGB images).
        """
        super(Diffuser, self).__init__()
        # TODO: Define an encoder-decoder architecture for epsilon 
        # prediction, and add time step embeddings to condition the 
        # predictions.

        #先把时间信息加进去，再归一化、做激活和卷积。
        self.time_embedding = nn.Embedding(n_steps, 64) #理解为一张可训练的表，输入时间步 t，取出对应的一行 64 个数。
        # 新加的表按 labels 查表。类别和时间向量都是 64 维，可以逐项相加。
        self.class_embedding = nn.Embedding(num_classes, 64)
        self.stem = nn.Sequential(
            nn.Conv2d(img_channels, 32, 3, padding=1),
            nn.SiLU(),     #SiLU 计算 \(x\cdot\mathrm{sigmoid}(x)\)，平滑地压小负值。例如输入 -2、0、2，SiLU 输出约 -0.238、0、1.762～
        )
        self.down = nn.Conv2d(32, 64, 4, stride=2, padding=1)
        self.middle = nn.Sequential(
            nn.GroupNorm(8, 64),    #归一化层：在每张图内部把 64 个通道分成 8 组，每组 8 个通道，再用这一组的均值和方差调整特征的尺度～
            nn.SiLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.SiLU(),
        )
        self.up = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.SiLU(),
        )
        self.out = nn.Conv2d(64, img_channels, 3, padding=1)

    def forward(self, x, t, labels):
        """
        Forward pass of the diffusion model:
        Predict the noise added to x at a given time step t.

        Input:
          - x (torch.Tensor): Noisy input image, shape (batch_size, img_channels, height, width).
          - t (torch.Tensor): Time step indices, shape (batch_size,).
          - labels (torch.Tensor): Flower class IDs, shape (batch_size,).
        Output:
          - Predicted noise, shape same as x.
        """
        #每次接收一批带噪图片 x和它们各自的时间步 t，输出一批同样大小的噪声预测图
        # TODO: Implement the forward computation for a diffusion model
        skip = self.stem(x)                             # (B, 32, 24, 24)
        #down 把高宽减半，让后面的卷积能通过较小的特征图处理原图上更大范围的信息
        h = self.down(skip)                             # (B, 64, 12, 12)   
        #middle 处理已经加了时间信息的特征，up 再把高宽放回 24×24
        time = self.time_embedding(t)                  # (B, 64)
        flower = self.class_embedding(labels)          # (B, 64)
        condition = (time + flower).view(-1, 64, 1, 1)  # (B, 64, 1, 1)
        h = self.middle(h + condition)                 # (B, 64, 12, 12)
        h = self.up(h)                                  # (B, 32, 24, 24)
        return self.out(torch.cat((h, skip), dim=1))      # (B, 3, 24, 24)

    @torch.no_grad()
    def sample(self, shape, n_steps, labels):
        """
        Generate images by iteratively sampling from pure noise.

        Args:
        - shape (tuple): Shape of the generated images (batch_size, img_channels, height, width).
        - n_steps (int): Number of diffusion steps.
        - labels (torch.Tensor): One target flower class ID per image.

        Returns:
        - x_seq (list): List of images at each step of the reverse process.
        """
        self.eval()

        x_t = torch.randn(shape, device=next(self.parameters()).device)
        labels = labels.to(x_t.device)
        x_seq = [x_t]
        for t in reversed(range(n_steps)):
            x_t = self.p_theta_sampling(x_t, t, labels)
            x_seq.append(x_t)
        return x_seq

    def p_theta_sampling(self, x, t, labels):
        """
        Estimate x[t-1] given x[t] using the reverse diffusion process.

        Steps:
        1. Predict the noise added to x[t] using the model.
        2. Compute the mean of the reverse process based on the formula.
        3. Optionally add Gaussian noise for stochasticity if t > 0.

        Args:
        - model (Diffuser): The diffusion model.
        - x (torch.Tensor): Image at time step t, shape (batch_size, img_channels, height, width).
        - t (int): Current time step.
        - labels (torch.Tensor): Target flower class IDs, shape (batch_size,).

        Returns:
        - x_t_minus_1 (torch.Tensor): Estimated image at time step t-1.
        """
        # TODO:
        # Predict noise using the model and compute the mean for the reverse process.
        # Add Gaussian noise if t > 0 to simulate the stochastic nature of the process.

        #把当前这张带噪图，变成上一阶段的一张带噪图
        #第一步，让模型估计当前的噪声——第二步，用噪声预测算出上一阶段的均值——第三步，在这个中心附近抽样
        t_batch = torch.full((x.size(0),), t, dtype=torch.long, device=x.device)
        predicted_noise = self(x, t_batch, labels)

        noise_weight = betas[t] / one_minus_alphas_bar_sqrt[t]
        mean = (x - noise_weight * predicted_noise) / alphas_sqrt[t]

        if t == 0:
            return mean

        variance = betas[t] * (1 - alphas_bar[t - 1]) / (1 - alphas_bar[t])
        return mean + variance.sqrt() * torch.randn_like(x)



    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(self.state_dict(), path)

# Loss function for training
def diffusion_loss_fn(model, x_0, labels):
    """
    Compute the training loss for the diffusion model:
    This function compares the model's predicted noise with the actual noise.

    Steps:
      1. Randomly sample a batch of time steps t.
      2. Add Gaussian noise to x_0 to simulate the forward process.
      3. Predict the noise using the model.
      4. Compute the mean squared error between predicted and actual noise.

    Args:
      - model (Diffuser): The diffusion model.
      - x_0 (torch.Tensor): Original clean image, shape (batch_size, img_channels, height, width).
      - labels (torch.Tensor): Labels of the clean images, shape (batch_size,).

    Returns:
      - loss (torch.Tensor): Scalar value representing the loss.
    """
    batch_size = x_0.size(0)
    t = torch.randint(0, num_steps, size=(batch_size,), device=device)
    # Randomly sample time steps
    # TODO:
    # Compute coefficients for x_0 and noise at step t.
    # Generate noisy images using the diffusion forward process.
    # Use the model to predict noise and compute MSE loss.
    noise = torch.randn_like(x_0)

    signal_scale = alphas_bar_sqrt[t].view(-1, 1, 1, 1)
    noise_scale = one_minus_alphas_bar_sqrt[t].view(-1, 1, 1, 1)
    x_t = signal_scale * x_0 + noise_scale * noise

    predicted_noise = model(x_t, t, labels)
    return (predicted_noise - noise).square().mean()



# Sampling function with visualization
def visualize_sampling(model, sample_shape, n_steps, labels, save_path):
    """Visualize the sampling process during training."""
    model.eval()
    x_seq = model.sample(sample_shape, n_steps, labels)
    
    num_shows = 10  # Number of steps to display
    steps = np.linspace(0, len(x_seq) - 1, num_shows, dtype=int)
    fig, axes = plt.subplots(1, num_shows, figsize=(15, 5))

    for ax, step in zip(axes, steps):
        frame = x_seq[step][0].clamp(-1, 1)
        image = (frame + 1) / 2
        ax.imshow(image.permute(1, 2, 0).cpu().numpy())
        ax.axis("off")
        ax.set_title(f"Step {step}")

    plt.suptitle("Sampling Visualization")
    fig.savefig(save_path)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(vis_root, exist_ok=True)

    # Load data
    training_dataloader, validation_dataloader = create_flower_dataloaders(
        batch_size, data_root, img_width, img_height
    )

    # Initialize model, optimizer, and scheduler
    class_to_idx = training_dataloader.dataset.dataset.class_to_idx
    model = Diffuser(n_steps=num_steps, num_classes=len(class_to_idx)).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    scheduler = exponential_decay(initial_learning_rate=1e-3, decay_rate=0.9, decay_epochs=5)

    sample_shape = (1, img_channel, img_width, img_height)  # Shape for visualization samples

    # Training loop
    for epoch in range(num_epochs):
        model.train()
        train_losses = []
        for images, labels in training_dataloader:
            images = images.to(device).float()
            labels = labels.to(device)
            # normalize images input to [-1, 1]
            images = 2 * images - 1
            loss = diffusion_loss_fn(model, images, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())
        
        avg_train_loss = sum(train_losses) / len(train_losses)

        print(f"Epoch: {epoch+1}/{num_epochs}, Train Loss: {avg_train_loss:.4f}")

    model.save(model_save_path)
    for flower, label in class_to_idx.items():
        # Reuse the same initial and intermediate noise for each flower class.
        torch.manual_seed(7)
        labels = torch.tensor([label], device=device)
        save_path = os.path.join(vis_root, f"{flower}.png")
        visualize_sampling(model, sample_shape, num_steps, labels, save_path)
