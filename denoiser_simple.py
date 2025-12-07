import torch
import torch.nn as nn
from model_simple_mlp import SimpleMLP


class SimpleDenoiser(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.net = SimpleMLP(
            input_dim=args.input_dim,
            hidden_dim=args.hidden_dim,
            embed_dim=args.embed_dim,
            D_dim=args.D_dim,
            num_layers=args.num_layers,
            num_classes=args.num_classes,
        )
        
        self.num_classes = args.num_classes
        self.label_drop_prob = args.label_drop_prob
        self.t_eps = args.t_eps
        self.noise_scale = args.noise_scale
        self.loss_type = args.loss_type
        self.pred_type = args.pred_type
        self.D_dim = args.D_dim

        self.method = args.sampling_method
        self.steps = args.num_sampling_steps
        self.cfg_scale = args.cfg
        self.cfg_interval = (args.interval_min, args.interval_max)
    
    def drop_labels(self, labels):
        drop = torch.rand(labels.shape[0], device=labels.device) < self.label_drop_prob
        out = torch.where(drop, torch.full_like(labels, self.num_classes), labels)
        return out
    
    def sample_t(self, n: int, device=None):
        t = torch.rand((n, 1), device=device)
        t = t.clip(self.t_eps, 1 - self.t_eps)
        t = t.squeeze(-1)
        return t
    
    def forward(self, x, labels):
        labels_dropped = self.drop_labels(labels) if self.training else labels
        
        t = self.sample_t(x.size(0), device=x.device)
        e = torch.randn_like(x) * self.noise_scale
        
        z = t.unsqueeze(-1) * x + (1 - t.unsqueeze(-1)) * e
        v = (x - z) / (1 - t.unsqueeze(-1)).clamp_min(self.t_eps)
        
        if self.pred_type == 'x':
            x_pred = self.net(z, t, labels_dropped)
            v_pred = (x_pred - z) / (1 - t.unsqueeze(-1)).clamp_min(self.t_eps)
            e_pred = (z - t.unsqueeze(-1) * x_pred) / (1 - t.unsqueeze(-1)).clamp_min(self.t_eps)
        elif self.pred_type == 'v':
            v_pred = self.net(z, t, labels_dropped)
            x_pred = z + (1 - t.unsqueeze(-1)) * v_pred
            e_pred = z - t.unsqueeze(-1) * v_pred
        elif self.pred_type == 'e':
            e_pred = self.net(z, t, labels_dropped)
            x_pred = (z - (1 - t.unsqueeze(-1)) * e_pred) / t.unsqueeze(-1).clamp_min(self.t_eps)
            v_pred = (z - e_pred) / t.unsqueeze(-1).clamp_min(self.t_eps)
        else:
            raise NotImplementedError
        
        if self.loss_type == 'x':
            # x
            loss = (x - x_pred) ** 2
        elif self.loss_type == 'v':
            # v
            loss = (v - v_pred) ** 2
        elif self.loss_type == 'e':
            # epsilon
            loss = (e - e_pred) ** 2
        else:
            raise NotImplementedError
        
        return loss.mean()
    
    @torch.no_grad()
    def generate(self, labels):
        device = labels.device
        bsz = labels.size(0)
        z = self.noise_scale * torch.randn(bsz, self.D_dim, device=device)
        timesteps = torch.linspace(0.0, 1.0, self.steps+1, device=device)
        
        if self.method == "euler":
            stepper = self._euler_step
        elif self.method == "heun":
            stepper = self._heun_step
        else:
            raise NotImplementedError
        
        for i in range(self.steps - 1):
            t = timesteps[i].expand(bsz)
            t_next = timesteps[i + 1].expand(bsz)
            z = stepper(z, t, t_next, labels)
        
        z = self._euler_step(z, timesteps[-2].expand(bsz), timesteps[-1].expand(bsz), labels)
        return z
    
    @torch.no_grad()
    def _forward_sample(self, z, t, labels):
        if self.pred_type == 'x':
            x_cond = self.net(z, t, labels)
            v_cond = (x_cond - z) / (1.0 - t.unsqueeze(-1)).clamp_min(self.t_eps)
        elif self.pred_type == 'v':
            v_cond = self.net(z, t, labels)
        elif self.pred_type == 'e':
            e_cond = self.net(z, t, labels)
            v_cond = (z - e_cond) / t.unsqueeze(-1).clamp_min(self.t_eps)
        else:
            raise NotImplementedError
        
        if self.pred_type == 'x':
            x_uncond = self.net(z, t, torch.full_like(labels, self.num_classes))
            v_uncond = (x_uncond - z) / (1.0 - t.unsqueeze(-1)).clamp_min(self.t_eps)
        elif self.pred_type == 'v':
            v_uncond = self.net(z, t, torch.full_like(labels, self.num_classes))
        elif self.pred_type == 'e':
            e_uncond = self.net(z, t, torch.full_like(labels, self.num_classes))
            v_uncond = (z - e_uncond) / t.unsqueeze(-1).clamp_min(self.t_eps)
        else:
            raise NotImplementedError
        
        low, high = self.cfg_interval
        interval_mask = (t < high) & ((low == 0) | (t > low))
        cfg_scale_interval = torch.where(interval_mask, self.cfg_scale, 1.0).unsqueeze(-1)
        
        return v_uncond + cfg_scale_interval * (v_cond - v_uncond)
    
    @torch.no_grad()
    def _euler_step(self, z, t, t_next, labels):
        v_pred = self._forward_sample(z, t, labels)
        z_next = z + (t_next - t).unsqueeze(-1) * v_pred
        return z_next
    
    @torch.no_grad()
    def _heun_step(self, z, t, t_next, labels):
        v_pred_t = self._forward_sample(z, t, labels)
        
        z_next_euler = z + (t_next - t).unsqueeze(-1) * v_pred_t
        v_pred_t_next = self._forward_sample(z_next_euler, t_next, labels)
        
        v_pred = 0.5 * (v_pred_t + v_pred_t_next)
        z_next = z + (t_next - t).unsqueeze(-1) * v_pred
        return z_next
