import torch
import torch.nn as nn
import torch.nn.functional as F

MLPAE_ENCODING_DIM = 64

class MLPAutoencoder(nn.Module):
    def __init__(self, encoding_dim, img_width, img_height, img_channel=3):
        super(MLPAutoencoder, self).__init__()
        '''
        TODO: Define the MLP autoencoder structure.
        
        Steps:
        1. Design the encoder with multiple layers to reduce the dimensionality.
        2. Design the decoder to reconstruct the input from the encoded representation.
        3. Ensure the architecture supports end-to-end training.
        '''

        pixels = img_channel * img_height * img_width
        
        #`ReLU` 放在隐藏层，最后的 Sigmoid 让每个输出像素都落在 [0, 1]。
        self.encoder = nn.Sequential(
            nn.Linear(pixels,256),nn.ReLU(),
            nn.Linear(256,128),nn.ReLU(),
            nn.Linear(128,encoding_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(encoding_dim,128),nn.ReLU(),
            nn.Linear(128,256),nn.ReLU(),
            nn.Linear(256,pixels), nn.Sigmoid(),
        )


    def forward(self, x):
        '''
        x: input images, dim: (Batch_size, IMG_CHANNEL, IMG_WIDTH, IMG_HEIGHT)
        return x: reconstructed images, dim: (Batch_size, IMG_CHANNEL, IMG_WIDTH, IMG_HEIGHT)

        TODO: Define the forward pass of the model.
        
        Steps:
        1. Process the input through the encoder.
        2. Pass the encoded representation through the decoder.
        3. Return the reconstructed output.
        '''

        #`flatten(1)` 保留第 0 维的批次大小 \(B\)，所以 (B, 3, 24, 24) 变成 (B, 1728)。解码后，`reshape_as(x)` 把像素排回图片。
        flat = x.flatten(1)
        z = self.encoder(flat)
        return self.decoder(z).reshape_as(x)
    
    @property
    def name(self):
        return "MLPAE"
