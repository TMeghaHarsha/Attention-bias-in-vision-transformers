"""Focused checks for Experiment A's attention supervision implementation."""
import torch
from .experiment_a_attention_alignment import alignment_loss
from .model import two_head_baseline

def test_attention_is_normalized_and_alignment_has_gradient():
    b,l,h,n=2,2,2,36
    logits=torch.randn(b,l,h,n,n,requires_grad=True)
    attention=logits.softmax(-1)
    assert torch.allclose(attention.sum(-1),torch.ones(b,l,h,n),atol=1e-6)
    occupancy=torch.zeros(b,n);occupancy[:,:12]=1
    loss=alignment_loss(attention,occupancy)
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    assert logits.grad.abs().sum()>0

def test_alignment_loss_matches_manual_formula():
    a=torch.full((1,1,1,2,2),.5)
    m=torch.tensor([[1.,0.]])
    expected=-torch.log(torch.tensor(.5+1e-8))
    assert torch.allclose(alignment_loss(a,m),expected)

def test_model_inference_requires_no_mask_and_attention_is_differentiable():
    model=two_head_baseline(img_size=96,patch_size=16,embed_dim=128,num_layers=2)
    x=torch.randn(1,3,96,96)
    logits,_=model(x,return_attn=True)
    maps=torch.stack(model.layer_attention_maps,dim=1)
    assert logits.shape==(1,2)
    assert maps.shape==(1,2,2,36,36)
    assert torch.allclose(maps.sum(-1),torch.ones(1,2,2,36),atol=1e-6)
    assert maps.requires_grad
