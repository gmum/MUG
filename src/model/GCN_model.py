import torch
import os
import random
import numpy as np
import torch.nn.functional as F
import torch_geometric
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

from torch_geometric.nn import GCNConv, global_mean_pool
from typing import List


class GCN(torch.nn.Module):

    def __init__(self, layers_num: int, model_dim: List[int], task: str, dropout_rate: List[float],
                 input_dim: int = 100, output_dim: int = 1):

        assert len(model_dim) == layers_num, 'A wrong number of hidden dimensions was specified'
        assert layers_num == len(dropout_rate), f'Specified {layers_num} convolutional layers, but {len(dropout_rate)} dropout rates '

        super().__init__()
        self.input = None
        self.final_conv_acts = None
        self.final_conv_grads = None
        self.task = task

        self.model_dim = model_dim
        self.layers_num = layers_num
        self.dropout_rate = dropout_rate
        self.conv_layers = [GCNConv(in_channels=input_dim,
                                    out_channels=model_dim[0])] + \
                            [GCNConv(in_channels=model_dim[i],
                                    out_channels=model_dim[i+1])
                            for i in range(0, layers_num-1)]

        self.drop_layers = [torch.nn.Dropout(p=self.dropout_rate[j])
                            for j in range(layers_num)]

        self.conv_layers = torch.nn.ModuleList(self.conv_layers)
        self.drop_layers = torch.nn.ModuleList(self.drop_layers)

        self.out_layer = torch.nn.Linear(model_dim[-1], output_dim)

    @property
    def device(self) -> torch.device:
        """Return the device that actually holds the model parameters."""
        return self.out_layer.weight.device

    @device.setter
    def device(self, value) -> None:
        self.to(torch.device(value))


    def _convolve(self, x, edge_index):
        for conv_layer, drop_layer in zip(self.conv_layers, self.drop_layers):
            x = conv_layer(x, edge_index)
            x = drop_layer(x)
            x = F.relu(x, inplace=False)
        return x


    def activations_hook(self, grad):
        self.final_conv_grads = grad


    def _convolve_mc_batch(self, x, edge_index, sample_count):
        """Convolve independent dropout samples over one shared graph."""
        expanded_x = x.unsqueeze(0).expand(sample_count, -1, -1)
        return self._convolve(expanded_x, edge_index)


    def forward(
        self,
        data,
        evaluate: bool = False,
        n_models: int = 1,
        collect_grad: bool = True,
        collect_input_grad: bool | None = None,
        mc_batch_size: int = 1,
    ):
        if n_models <= 0:
            raise ValueError("n_models must be positive")
        if mc_batch_size <= 0:
            raise ValueError("mc_batch_size must be positive")

        if evaluate:
            self.eval()

        device = self.device
        x0 = data.x.to(device=device, dtype=torch.float32)
        edge_index = data.edge_index.to(device)
        # Preserve upstream gradients (e.g. a learnable explainer mask).  Setting
        # ``requires_grad`` directly is only legal for leaf tensors.
        if collect_input_grad is None:
            collect_input_grad = collect_grad
        if collect_input_grad:
            if not x0.requires_grad:
                x0.requires_grad_(True)
            elif not x0.is_leaf:
                x0.retain_grad()
        self.input = x0 # for gradient accumulation --> saliency map
        self.final_conv_grads = None

        if mc_batch_size == 1:
            acts = [self._convolve(x0, edge_index) for _ in range(n_models)]
            self.final_conv_acts = torch.stack(acts, dim=0)
        else:
            batch = getattr(data, "batch", None)
            if batch is not None and batch.numel() > 0 and int(batch.max()) != 0:
                raise ValueError("MC batching currently requires one input graph")
            chunks = [
                self._convolve_mc_batch(
                    x0,
                    edge_index,
                    min(mc_batch_size, n_models - start),
                )
                for start in range(0, n_models, mc_batch_size)
            ]
            self.final_conv_acts = torch.cat(chunks, dim=0)

        if collect_grad and self.final_conv_acts.requires_grad:
            self.final_conv_acts.register_hook(self.activations_hook)

        if mc_batch_size == 1:
            batch = data.batch.to(device)
            y = torch.stack(
                [
                    self.out_layer(global_mean_pool(x, batch))
                    for x in torch.unbind(self.final_conv_acts)
                ]
            )
        else:
            pooled = self.final_conv_acts.mean(dim=1)
            y = self.out_layer(pooled).unsqueeze(1)

        mu = torch.mean(y, dim=0)

        sigma = torch.var(y, dim=0, unbiased=n_models > 1)
        return mu, sigma

    @staticmethod
    def seed_everything(seed=1):                                                  
        random.seed(seed)                                                            
        torch.manual_seed(seed)                                                      
        torch.cuda.manual_seed_all(seed)                                             
        np.random.seed(seed)                                                         
        os.environ['PYTHONHASHSEED'] = str(seed)                                     
        torch.backends.cudnn.deterministic = True                                    
        torch.backends.cudnn.benchmark = False
        # torch.use_deterministic_algorithms(True)
