import argparse
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
import os
import copy
from tqdm import tqdm

from denoiser_simple import SimpleDenoiser
import csv


class ToyDataset(Dataset):
    """Generate 2D toy dataset"""
    def __init__(self, num_samples=10000, num_classes=5, projection_matrix=None):
        self.num_samples = num_samples
        self.num_classes = num_classes
        self.projection_matrix = projection_matrix
        self.data, self.labels = self.generate_data()
    
    def generate_data(self):
        """Generate 2D data for different classes"""
        samples_per_class = self.num_samples // self.num_classes
        data_list = []
        label_list = []
        
        for cls in range(self.num_classes):
            if cls == 0:  # Circle
                theta = np.random.uniform(0, 2*np.pi, samples_per_class)
                r = np.random.normal(2, 0.05, samples_per_class)
                x = r * np.cos(theta)
                y = r * np.sin(theta)
            elif cls == 1:  # Square corners
                corner = np.random.randint(0, 4, samples_per_class)
                x = np.where(corner < 2, -2, 2) + np.random.normal(0, 0.05, samples_per_class)
                y = np.where((corner == 0) | (corner == 3), -2, 2) + np.random.normal(0, 0.05, samples_per_class)
            elif cls == 2:  # Diagonal line
                x = np.random.uniform(-2, 2, samples_per_class)
                y = x + np.random.normal(0, 0.05, samples_per_class)
            elif cls == 3:  # Anti-diagonal line
                x = np.random.uniform(-2, 2, samples_per_class)
                y = -x + np.random.normal(0, 0.05, samples_per_class)
            elif cls == 4:  # Spiral
                theta = np.random.uniform(0, 4*np.pi, samples_per_class)
                r = 0.5 * theta / np.pi
                r = r + np.random.normal(0, 0.05, samples_per_class)
                x = r * np.cos(theta)
                y = r * np.sin(theta)
            else:
                raise ValueError("Unsupported class index")
            
            data_list.append(np.stack([x, y], axis=1))
            label_list.append(np.full(samples_per_class, cls))
    
        data = np.concatenate(data_list, axis=0).astype(np.float32)
        data = data @ self.projection_matrix.T
        labels = np.concatenate(label_list, axis=0).astype(np.int64)
        
        indices = np.random.permutation(len(data))
        data = data[indices]
        labels = labels[indices]
        
        return data, labels
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        return torch.from_numpy(self.data[idx]), self.labels[idx]

def visualize_samples(real_data, real_labels, gen_data, gen_labels, projection_matrix, epoch, save_path, num_classes=5):
    """Visualize real and generated data"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    real_data_2d = real_data @ projection_matrix
    gen_data_2d = gen_data @ projection_matrix
    
    for cls in range(num_classes):
        mask = real_labels == cls
        axes[0].scatter(real_data_2d[mask, 0], real_data_2d[mask, 1], alpha=0.5, s=10, label=f'Class {cls}')
    axes[0].set_title('Ground Truth')
    axes[0].legend()
    axes[0].set_xlim(-4, 4)
    axes[0].set_ylim(-4, 4)
    
    for cls in range(num_classes):
        mask = gen_labels == cls
        axes[1].scatter(gen_data_2d[mask, 0], gen_data_2d[mask, 1], alpha=0.5, s=10, label=f'Class {cls}')
    axes[1].set_title(f'Generated Data (Epoch {epoch})')
    axes[1].legend()
    axes[1].set_xlim(-4, 4)
    axes[1].set_ylim(-4, 4)
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def plot_loss_curve(loss_history, save_path):
    """Plot loss curve"""
    csv_path = save_path.replace('.png', '.csv')
    with open(csv_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['epoch', 'loss'])
        for epoch, loss in enumerate(loss_history):
            writer.writerow([epoch, loss])
    
    plt.figure(figsize=(10, 6))
    plt.plot(loss_history)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss Curve')
    plt.grid(True)
    plt.savefig(save_path)
    plt.close()

def get_args_parser():
    parser = argparse.ArgumentParser('Simple 2D JiT Experiment', add_help=False)
    
    # Model parameters
    parser.add_argument('--input_dim', default=2, type=int)
    parser.add_argument('--hidden_dim', default=256, type=int)
    parser.add_argument('--embed_dim', default=128, type=int)
    parser.add_argument('--D_dim', default=2, type=int)
    parser.add_argument('--num_layers', default=5, type=int)
    parser.add_argument('--num_classes', default=5, type=int)
    
    # Training parameters
    parser.add_argument('--epochs', default=1000, type=int)
    parser.add_argument('--batch_size', default=1024, type=int)
    parser.add_argument('--lr', default=1e-3, type=float)
    parser.add_argument('--weight_decay', default=0.0, type=float)
    parser.add_argument('--loss_type', default='v', type=str, choices=['x', 'v', 'e'])
    parser.add_argument('--pred_type', default='v', type=str, choices=['x', 'v', 'e'])
    
    # JiT parameters
    parser.add_argument('--noise_scale', default=1.0, type=float)
    parser.add_argument('--t_eps', default=5e-2, type=float)
    parser.add_argument('--label_drop_prob', default=0, type=float)
    
    # Sampling parameters
    parser.add_argument('--sampling_method', default='euler', type=str)
    parser.add_argument('--num_sampling_steps', default=50, type=int)
    parser.add_argument('--cfg', default=1.5, type=float)
    parser.add_argument('--interval_min', default=0.0, type=float)
    parser.add_argument('--interval_max', default=1.0, type=float)
    
    # Others
    parser.add_argument('--device', default='cuda', type=str)
    parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--eval_freq', default=100, type=int)
    parser.add_argument('--num_samples', default=50000, type=int)
    
    return parser

def main(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Create projection matrix
    A = torch.randn(args.D_dim, args.input_dim)
    P, _ = torch.linalg.qr(A)
    P_numpy = P.cpu().numpy()

    output_dir = f'./output_2d_loss{args.loss_type}_pred{args.pred_type}_D{args.D_dim}'
    os.makedirs(output_dir, exist_ok=True)
    
    device = torch.device(args.device)
    
    dataset = ToyDataset(num_samples=args.num_samples, num_classes=args.num_classes, projection_matrix=P_numpy)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    model = SimpleDenoiser(args).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_history = []

    print(f"Start training for {args.epochs} epochs")
    
    total_steps = args.epochs * len(dataloader)
    pbar = tqdm(total=total_steps, desc="Training")
    
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0
        
        for x, labels in dataloader:
            x = x.to(device)
            labels = labels.to(device)
            
            loss = model(x, labels)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            pbar.set_postfix({'epoch': f'{epoch}/{args.epochs}', 'loss': f'{loss.item():.4f}'})
            pbar.update(1)
        
        avg_loss = total_loss / len(dataloader)
        loss_history.append(avg_loss)

        if epoch % args.eval_freq == 0 or epoch == args.epochs - 1:
            model.eval()
            model_state_dict = copy.deepcopy(model.state_dict())
            
            with torch.no_grad():
                gen_labels = torch.arange(args.num_classes).repeat(2000).to(device)
                gen_data = model.generate(gen_labels).cpu().numpy()
                gen_labels = gen_labels.cpu().numpy()
            
            model.load_state_dict(model_state_dict)
            
            real_data = dataset.data[:2000]
            real_labels = dataset.labels[:2000]
            visualize_samples(real_data, real_labels, gen_data, gen_labels, P_numpy, 
                            epoch, os.path.join(output_dir, f'epoch_{epoch}.png'),
                            num_classes=args.num_classes)
    
    pbar.close()
    print("Training completed!")

    print("Plotting loss curve...")
    plot_loss_curve(loss_history, os.path.join(output_dir, 'loss_curve.png'))

    print("Saving model...")
    model_save_path = os.path.join(output_dir, 'model_final.pth')
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'args': args,
        'loss_history': loss_history,
        'projection_matrix': P_numpy
    }, model_save_path)
    print(f"Model saved to: {model_save_path}")

if __name__ == '__main__':
    args = get_args_parser().parse_args()
    main(args)
