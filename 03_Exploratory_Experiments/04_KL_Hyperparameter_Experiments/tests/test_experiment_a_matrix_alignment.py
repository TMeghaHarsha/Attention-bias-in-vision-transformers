import numpy as np
import pytest
import torch
from PIL import Image

from . import dataset as ds
from .experiment_a_matrix_alignment import matrix_alignment_loss
from .model import two_head_masked

def test_matrix_alignment_kl_has_finite_nonzero_learned_grad_and_detached_target():
    b,l,h,n=2,2,2,36
    z=torch.randn(b,l,h,n,n,requires_grad=True)
    learned=z.softmax(-1)
    mask_logits=torch.rand(b,n,requires_grad=True)
    mask=mask_logits.softmax(1)
    target=mask[:,None,None,None,:].expand(b,l,1,n,n)
    attention=torch.cat([learned,target],dim=2)
    loss=matrix_alignment_loss(attention)
    loss.backward()
    assert torch.isfinite(loss)
    assert z.grad is not None and torch.isfinite(z.grad).all() and z.grad.abs().sum()>0
    assert mask_logits.grad is None or mask_logits.grad.abs().sum()==0  # target branch gets no signal

def test_kl_loss_matches_manual_distribution_kl():
    learned=torch.tensor([[[[[.75,.25],[.25,.75]],[[.5,.5],[.5,.5]]]]],requires_grad=True)
    target=torch.tensor([[[[[1.,0.],[1.,0.]]]]])
    attention=torch.cat([learned,target],dim=2)
    expected=(-torch.log(torch.tensor(.75))-torch.log(torch.tensor(.25))-2*torch.log(torch.tensor(.5)))/4
    assert torch.allclose(matrix_alignment_loss(attention),expected,atol=1e-6)

def test_mask_head_forward_rows_are_normalized_and_no_mask_is_rejected():
    model=two_head_masked(img_size=96,patch_size=16,embed_dim=128,num_layers=2).eval()
    x=torch.randn(1,3,96,96);m=torch.zeros(1,36);m[:,0]=.5;m[:,1]=.5
    logits,_=model(x,mask=m,return_attn=True)
    assert logits.shape==(1,2)
    assert len(model.layer_attention_maps)==2
    for layer in model.layer_attention_maps:
        assert layer.shape==(1,3,36,36)
        assert torch.allclose(layer.sum(-1),torch.ones(1,3,36),atol=1e-6)
        assert torch.allclose(layer[:,2],m[:,None,:].expand(1,36,36))
    with pytest.raises(ValueError,match='mask tensor'):
        model(x)

def test_trimap_labels_and_synthetic_patch_occupancy():
    trimap=Image.fromarray(np.array([[1,2,3]],dtype=np.uint8))
    assert ds.trimap_to_binary_mask(trimap).tolist()==[[1.,0.,0.]]
    mask=np.zeros((96,96),dtype=np.float32)
    mask[:16,:16]=1.;mask[:8,16:32]=1.
    patches=ds.binary_mask_to_patch_mask(mask,96,16).reshape(6,6)
    assert patches[0,0]==1.
    assert patches[0,1]==.5
    assert patches[0,2]==0.

def test_alignment_rejects_bad_shapes_and_nonprobability_rows():
    with pytest.raises(ValueError):matrix_alignment_loss(torch.rand(1,2,36,36))
    a=torch.rand(1,1,3,36,36)
    with pytest.raises(ValueError,match='rows must sum to one'):matrix_alignment_loss(a)
