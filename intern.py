
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# ====== Step 1: Generate QAM Dataset ======
def generate_qam_symbols(M):
    """
    Generates QAM constellation symbols for both square and non-square M values.
    """
    if M == 8:
        # A common 8-QAM constellation: 4 points on a square, 4 on the axes.
        re = np.array([-1, -1, 1, 1, 3, -3, 0, 0])
        im = np.array([1, -1, 1, -1, 0, 0, 3, -3])
        constellation = re + 1j * im
    elif M == 32:
        # A common 32-QAM constellation is a 4x8 rectangular grid.
        re = np.arange(-7, 8, 2)  # [-7, -5, -3, -1, 1, 3, 5, 7] (8 points)
        im = np.arange(-3, 4, 2)   # [-3, -1, 1, 3] (4 points)
        constellation = np.array([x + 1j * y for y in im for x in re])
    else:
        # Original logic for perfect squares (4, 16, 64, 256, etc.)
        m = int(np.sqrt(M))
        if m ** 2 != M:
            raise ValueError(f"M={M} is not a supported modulation order. Only M=8, M=32, and perfect squares are supported.")
        re = np.arange(-m + 1, m, 2)
        im = np.arange(-m + 1, m, 2)
        constellation = np.array([x + 1j*y for y in im[::-1] for x in re])

    # Normalize the constellation to have a mean power of 1
    constellation /= np.sqrt((np.abs(constellation) ** 2).mean())
    return constellation

def generate_qam_dataset(M_list, num_samples=1000, sample_length=128, snr_db=20):
    iq_data, labels = [], []
    for label, M in enumerate(M_list):
        constellation = generate_qam_symbols(M)
        for _ in range(num_samples):
            symbols = np.random.choice(constellation, sample_length)
            noise_power = 10 ** (-snr_db / 10)
            noise = (np.random.randn(sample_length) + 1j * np.random.randn(sample_length)) * np.sqrt(noise_power / 2)
            noisy_symbols = symbols + noise
            iq_vector = np.stack((np.real(noisy_symbols), np.imag(noisy_symbols)), axis=0)
            iq_data.append(iq_vector)
            labels.append(label)
    return np.array(iq_data), np.array(labels)

def plot_examples(iq_data, labels, M_list, num_examples=5):
    fig, axs = plt.subplots(1, num_examples, figsize=(15, 3))
    for i in range(num_examples):
        ax = axs[i]
        signal = iq_data[i]
        ax.plot(signal[0], signal[1], '.', alpha=0.5)
        ax.set_title(f"{M_list[labels[i]]}-QAM")
        ax.set_xlabel("I")
        ax.set_ylabel("Q")
    plt.tight_layout()
    plt.show()

# ====== Step 2: Define ACGAN ======
class Generator(nn.Module):
    def __init__(self, noise_dim, num_classes, signal_length=128):
        super().__init__()
        self.label_emb = nn.Embedding(num_classes, num_classes)
        self.model = nn.Sequential(
            nn.Linear(noise_dim + num_classes, 256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, 2 * signal_length),
            nn.Tanh()
        )

    def forward(self, z, labels):
        x = torch.cat((z, self.label_emb(labels)), dim=1)
        out = self.model(x)
        return out.view(-1, 2, 128)

class Discriminator(nn.Module):
    def __init__(self, num_classes, signal_length=128):
        super().__init__()
        self.model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(2 * signal_length, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
        )
        self.adv = nn.Linear(256, 1)
        self.aux = nn.Linear(256, num_classes)

    def forward(self, x):
        features = self.model(x)
        validity = self.adv(features)
        label = self.aux(features)
        return validity, label

def get_dataloader(iq_data, labels, batch_size=64):
    x = torch.tensor(iq_data, dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.long)
    dataset = TensorDataset(x, y)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)

# ====== Step 3: Train ACGAN ======
def train_acgan(generator, discriminator, dataloader, num_classes, noise_dim=100, epochs=10, device='cpu'):
    gen_opt = torch.optim.Adam(generator.parameters(), lr=2e-4)
    disc_opt = torch.optim.Adam(discriminator.parameters(), lr=2e-4)
    criterion_adv = nn.BCEWithLogitsLoss()
    criterion_aux = nn.CrossEntropyLoss()

    generator.to(device)
    discriminator.to(device)

    for epoch in range(epochs):
        for real_data, real_labels in dataloader:
            bs = real_data.size(0)
            real_data, real_labels = real_data.to(device), real_labels.to(device)

            # === Train Discriminator ===
            z = torch.randn(bs, noise_dim).to(device)
            fake_labels = torch.randint(0, num_classes, (bs,), device=device)
            fake_data = generator(z, fake_labels)

            real_valid, real_cls = discriminator(real_data)
            fake_valid, fake_cls = discriminator(fake_data.detach())

            loss_real = criterion_adv(real_valid.squeeze(), torch.ones(bs, device=device))
            loss_fake = criterion_adv(fake_valid.squeeze(), torch.zeros(bs, device=device))
            loss_cls = criterion_aux(real_cls, real_labels)

            d_loss = loss_real + loss_fake + loss_cls
            disc_opt.zero_grad()
            d_loss.backward()
            disc_opt.step()

            # === Train Generator ===
            gen_valid, gen_cls = discriminator(fake_data)
            g_loss_adv = criterion_adv(gen_valid.squeeze(), torch.ones(bs, device=device))
            g_loss_aux = criterion_aux(gen_cls, fake_labels)

            g_loss = g_loss_adv + g_loss_aux
            gen_opt.zero_grad()
            g_loss.backward()
            gen_opt.step()

        print(f"Epoch {epoch+1}/{epochs} | D Loss: {d_loss.item():.4f} | G Loss: {g_loss.item():.4f}")
    print("Training complete.")

# ====== Step 4: Main Script ======
if __name__ == "__main__":
    # Corrected M_list to include non-square values that are now supported
    M_list = [4, 8, 16, 32, 64]
    print("Generating QAM dataset...")
    iq_data, labels = generate_qam_dataset(M_list, num_samples=500, sample_length=128, snr_db=20)
    plot_examples(iq_data, labels, M_list)

    print("Setting up model...")
    dataloader = get_dataloader(iq_data, labels, batch_size=64)
    generator = Generator(noise_dim=100, num_classes=len(M_list))
    discriminator = Discriminator(num_classes=len(M_list))

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Training ACGAN on QAM signals using {device}...")
    train_acgan(generator, discriminator, dataloader, num_classes=len(M_list), device=device, epochs=10)

    # Test discriminator on one batch
    test_batch = next(iter(dataloader))[0].to(device)
    with torch.no_grad():
        _, preds = discriminator(test_batch)
        predicted_labels = torch.argmax(preds, dim=1).cpu().numpy()
    print("Predicted QAM types for sample batch:", [M_list[p] for p in predicted_labels[:10]])