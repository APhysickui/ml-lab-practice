import torch
from torch import nn
from torch.nn import functional as F

from Autoencoder import Encoder, Decoder

VAE_ENCODING_DIM = 64

# Define the Variational Encoder
class VarEncoder(nn.Module):
    def __init__(self, encoding_dim):
        '''
        encoding_dim: the dimension of the latent vector produced by the encoder
        '''
        super(VarEncoder, self).__init__()
        # TODO: implement the encoder
        self.conv = Encoder(encoding_dim).conv
        #mu 里有 64 个均值，决定每个维度的采样中心。
        #log_var 里有 64 个对数方差，决定每个维度的采样范围。全连接层可以输出任意实数，取指数就能得到正的方差。
        self.mu_layer = nn.Linear(128 * 6 * 6, encoding_dim)
        self.log_var_layer = nn.Linear(128 * 6 * 6, encoding_dim)


    def forward(self, x):
        '''
        x: input images, dim: (Batch_size, 3, IMG_WIDTH, IMG_HEIGHT)
        return mu: mean of the distribution, dim: (Batch_size, encoding_dim)
        return log_var: log of the variance of the distribution, dim: (Batch_size, encoding_dim)
        '''
        
        # TODO: implement the forward pass
        features = self.conv(x).flatten(1)
        mu = self.mu_layer(features)
        log_var = self.log_var_layer(features)
        
        return mu, log_var

# Define the Decoder
class VarDecoder(nn.Module):
    def __init__(self, encoding_dim):
        '''
        encoding_dim: the dimension of the latent vector produced by the encoder
        '''
        super(VarDecoder, self).__init__()
        # TODO: implement the decoder
        self.net = Decoder(encoding_dim)

    def forward(self, v):
        '''
        v: latent vector, dim: (Batch_size, encoding_dim)
        return x: reconstructed images, dim: (Batch_size, 3, IMG_WIDTH, IMG_HEIGHT)
        '''
        
        # TODO: implement the forward pass
        x = self.net(v)
        return x

# Define the Variational Autoencoder
class VarAutoencoder(nn.Module):
    def __init__(self, encoding_dim):
        super(VarAutoencoder, self).__init__()
        self.encoder = VarEncoder(encoding_dim)
        self.decoder = VarDecoder(encoding_dim)

    @property
    def name(self):
        return "VAE"

    def reparameterize(self, mu, log_var):
        '''
        mu: mean of the distribution, dim: (Batch_size, encoding_dim)
        log_var: log of the variance of the distribution, dim: (Batch_size, encoding_dim)
        return v: sampled latent vector, dim: (Batch_size, encoding_dim)
        '''
        
        
        # TODO: implement the reparameterization trick to sample v
        #重参数化：一次前向里，`eps` 抽到后就当作一个已知数，`z` 仍然通过加法和乘法依赖 mu、`std`。所以重建得不好时，`loss.backward()` 可以沿着这条计算路径告诉编码器怎样调整采样中心和范围
        std = torch.exp(0.5 * log_var)  # 从对数方差得到标准差
        eps = torch.randn_like(std)    # 每张图、每一维都抽一个标准正态值
        z = mu + std * eps             # (B, 64)

        return z
        
    def forward(self, x):
        '''
        x: input images, dim: (Batch_size, 3, IMG_WIDTH, IMG_HEIGHT)
        return x: reconstructed images, dim: (Batch_size, 3, IMG_WIDTH, IMG_HEIGHT)
        return mu: mean of the distribution, dim: (Batch_size, encoding_dim)
        return log_var: log of the variance of the distribution, dim: (Batch_size, encoding_dim)
        '''
        # TODO: implement the forward pass

        mu, log_var = self.encoder(x)          # 原图 → 分布参数
        z = self.reparameterize(mu, log_var)  # 分布参数 → 抽一个编码
        x = self.decoder(z)                    # 编码 → 重建图
        return x, mu, log_var


# Loss Function
def VAE_loss_function(outputs, images):
    '''
    outputs: (x, mu, log_var)
    images: input/original images, dim: (Batch_size, 3, IMG_WIDTH, IMG_HEIGHT)
    return loss: the loss value, dim: (1)
    '''
    # TODO: implement the loss function for VAE
    reconstructed, mu, log_var = outputs
    reconstruction = F.mse_loss(reconstructed, images, reduction="sum")
    kl = 0.5 * (mu.square() + log_var.exp() - 1 - log_var).sum()
    return (reconstruction + kl) / images.size(0)

