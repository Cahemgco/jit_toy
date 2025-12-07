import argparse
import torch
import matplotlib.pyplot as plt
import os
from matplotlib.animation import FuncAnimation, PillowWriter

from denoiser_simple import SimpleDenoiser


def generate_animation(model, labels, num_steps, save_path, device, args, P, num_classes=5):
    """Generate animation from t=0 to t=1"""
    model.eval()
    
    all_samples = []
    timesteps = []
    
    with torch.no_grad():
        batch_size = len(labels)
        x = torch.randn(batch_size, args.D_dim, device=device) * args.noise_scale
        
        t_schedule = torch.linspace(args.t_eps, 1.0, num_steps, device=device)
        
        x_2d = x @ P

        for i, t in enumerate(t_schedule):
            all_samples.append(x_2d.cpu().numpy().copy())
            timesteps.append(t.item())
            
            if i < len(t_schedule) - 1:
                t_batch = t.repeat(batch_size)
                dt = t_schedule[i+1] - t
                
                v = model._forward_sample(x, t_batch, labels)
                
                x = x + v * dt
                x_2d = x @ P
    
    fig, ax = plt.subplots(figsize=(8, 8))
    
    def update(frame):
        ax.clear()
        data = all_samples[frame]
        t = timesteps[frame]
        
        for cls in range(num_classes):
            mask = labels.cpu().numpy() == cls
            ax.scatter(data[mask, 0], data[mask, 1], alpha=0.5, s=10, label=f'Class {cls}')
        
        ax.set_xlim(-4, 4)
        ax.set_ylim(-4, 4)
        ax.set_title(f'Generation Process (t={t:.3f})')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    anim = FuncAnimation(fig, update, frames=len(all_samples), interval=100)
    writer = PillowWriter(fps=10)
    anim.save(save_path, writer=writer)
    plt.close()
    print(f"Animation saved to: {save_path}")


def get_args_parser():
    parser = argparse.ArgumentParser('Visualize 2D Generation Process', add_help=False)
    
    parser.add_argument('--model_path', required=True, type=str, help='Path to saved model checkpoint')
    parser.add_argument('--output_path', default=None, type=str, help='Path to save animation (default: same dir as model)')
    parser.add_argument('--num_samples_per_class', default=1000, type=int, help='Number of samples per class')
    parser.add_argument('--num_steps', default=50, type=int, help='Number of steps for generation')
    parser.add_argument('--device', default='cuda', type=str)
    parser.add_argument('--seed', default=0, type=int)
    
    return parser


def main(args):
    torch.manual_seed(args.seed)
    
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    
    print(f"Loading model from: {args.model_path}")
    checkpoint = torch.load(args.model_path, map_location=device)
    
    model_args = checkpoint['args']
    P = checkpoint['projection_matrix']
    P = torch.tensor(P)
    P = P.to(device)

    model = SimpleDenoiser(model_args).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"Model loaded successfully!")
    print(f"Model config: loss_type={model_args.loss_type}, pred_type={model_args.pred_type}, D_dim={model_args.D_dim}")
    
    gen_labels = torch.arange(model_args.num_classes).repeat(args.num_samples_per_class).to(device)

    if args.output_path is None:
        model_dir = os.path.dirname(args.model_path)
        args.output_path = os.path.join(model_dir, 'generation_animation.gif')
    
    print(f"Generating animation with {args.num_steps} steps...")
    generate_animation(
        model, 
        gen_labels, 
        args.num_steps, 
        args.output_path, 
        device, 
        model_args,
        P, 
        num_classes=model_args.num_classes
    )
    
    print(f"Done! Animation saved to: {args.output_path}")


if __name__ == '__main__':
    args = get_args_parser().parse_args()
    main(args)
