"""Gradients of the attention layer and of the whole model in training mode, against finite differences. Run: python test_revgat.py"""
import types

import torch

from revgat import GATConv, RevGAT, loss_fn

# destination of each edge: a node with one edge is what edge dropping creates and a full graph never has
CASES = {"several edges": [1, 1, 1, 3, 3, 3], "one node with a single edge": [0, 1, 1, 1, 3, 3],
         "all single edges": [0, 1, 2, 3, 4], "nodes with no edges": [1, 1, 1, 4, 4, 4]}

for name, dst in CASES.items():
    torch.manual_seed(0)
    conv = GATConv(6, 4, 2, 0.0).double()
    graph = types.SimpleNamespace(src=torch.tensor([1, 0, 2, 3, 4, 1][:len(dst)]), dst=torch.tensor(dst),
                                  deg_sqrt=torch.tensor([2.0, 3, 2, 1, 2]).double().sqrt().view(-1, 1, 1))
    x = torch.randn(5, 6).double().requires_grad_()

    def run(x, fc, attn, res):
        params = {"fc.weight": fc, "attn_l": attn, "res_fc.weight": res}
        return torch.func.functional_call(conv, params, (graph, x))

    inputs = (x, *(p.detach().clone().requires_grad_() for p in (conv.fc.weight, conv.attn_l, conv.res_fc.weight)))
    assert torch.autograd.gradcheck(run, inputs), name
    print("ok", name)

N_NODES, N_CLASSES = 9, 4
pairs = torch.tensor([[0, 1], [0, 2], [0, 3], [0, 4], [0, 5], [1, 2], [3, 4], [5, 6]])
src = torch.cat([pairs[:, 0], pairs[:, 1], torch.arange(N_NODES)])
dst = torch.cat([pairs[:, 1], pairs[:, 0], torch.arange(N_NODES)])
graph = types.SimpleNamespace(src=src, dst=dst, deg_sqrt=torch.bincount(dst).double().sqrt().view(-1, 1, 1))
settings = types.SimpleNamespace(hidden=3, heads=2, dropout=0.5, input_drop=0.3, edge_drop=0.46)
labels = torch.arange(N_NODES) % N_CLASSES

for name, ranked in (("whole model", False), ("whole model on ranked input", True)):
    for seed in range(3):
        torch.manual_seed(seed)
        model = RevGAT((settings.hidden * 5 if ranked else 6) + N_CLASSES, N_CLASSES, settings, ranked).double().train()
        feat = torch.randint(0, N_CLASSES + 1, (N_NODES, 5)).double() if ranked else torch.randn(N_NODES, 6).double()
        feat = torch.cat([feat, torch.rand(N_NODES, N_CLASSES).double()], 1)
        names = [k for k, _ in model.named_parameters()]

        def run_model(*params):
            torch.manual_seed(100 + seed)  # the same dropout and edge drop on every call
            return loss_fn(torch.func.functional_call(model, dict(zip(names, params)), (graph, feat)), labels, 0.02)

        assert torch.autograd.gradcheck(run_model, tuple(p.detach().clone().requires_grad_() for p in model.parameters())), name
    print("ok", name)
