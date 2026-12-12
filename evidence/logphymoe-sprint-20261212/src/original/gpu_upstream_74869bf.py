"""Verbatim class and loss from allthingsraman/Raman-generation, train_paras.py.
Commit 74869bf8c0db0a0178c769650efff4640b17b198, lines 71-128 and 136-146.
Source: https://github.com/allthingsraman/Raman-generation (MIT per upstream README).
Loaded as AST declarations by stage0_gpu.py; never execute the training script top level.
"""
import torch
from torch import nn
from torch.nn import functional as F

class SpectroGen(nn.Module):
    def __init__(self):
        super(SpectroGen, self).__init__()
        # Encoder
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1)
        self.fc1 = nn.Linear(16*128*256, 512)
        self.fc_mu_img = nn.Linear(512, 256)
        self.fc_logvar_img = nn.Linear(512, 256)
        self.fc1_seq = nn.Linear(2, 512)
        self.bn_1 = nn.BatchNorm1d(512)

        # Decoder
        self.fc2 = nn.Linear(256, 16*128*256)
        self.dropout6 = nn.Dropout(0.25)
        self.deconv1 = nn.ConvTranspose2d(256, 128, kernel_size=3, stride=2, padding=1, output_padding=1)
        self.deconv2 = nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1)
        self.deconv3 = nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1)
        self.deconv4 = nn.ConvTranspose2d(32, 1, kernel_size=3, stride=2, padding=1, output_padding=1)
        self.fc2_seq = nn.Linear(16*128*256, 2)

    def encode(self, x, params_sequence):
        params_sequence = torch.tensor(params_sequence, dtype=torch.float32)
        x_seq = F.relu(self.fc1_seq(params_sequence))
        # x_seq = F.relu(self.bn_1(self.fc1_seq(params_sequence)))

        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = F.relu(self.conv4(x))
        x = torch.flatten(x, start_dim=1)
        x = F.relu(self.fc1(x))
        x = torch.add(x, x_seq)
        return self.fc_mu_img(x), self.fc_logvar_img(x), x_seq

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        x = F.relu(self.fc2(z))
        x = self.dropout6(x)
        x_seq = self.fc2_seq(x)
        x = x.view(-1, 256, 16, 128)
        x = F.relu(self.deconv1(x))
        x = F.relu(self.deconv2(x))
        x = F.relu(self.deconv3(x))
        x = torch.sigmoid(self.deconv4(x))
        return x, x_seq

    def forward(self, x, params_sequence):
        mu_img, logvar_img, mu_seq = self.encode(x, params_sequence)
        z_img = self.reparameterize(mu_img, logvar_img)
        recon_img, recon_seq = self.decode(z_img)
        return recon_img, recon_seq, mu_img, logvar_img, mu_seq

def loss_function(recon_x_img, recon_x_seq, x_img, x_seq, mu_img, logvar_img, mu_seq):
    recon_x_img = recon_x_img.float()
    recon_x_seq = recon_x_seq.float()
    x_img = x_img.float()
    x_seq = x_seq.float()
    mu_img = mu_img.float()
    logvar_img = logvar_img.float()
    BCE_img = F.binary_cross_entropy(recon_x_img, x_img, reduction='sum')
    BCE_seq = F.mse_loss(recon_x_seq, x_seq, reduction='sum')
    KLD_img = -0.5 * torch.sum(1 + logvar_img - mu_img.pow(2) - logvar_img.exp())
    return BCE_img + BCE_seq + KLD_img
