import torch
from results.next_research_phase.models.entropy_attention_d2 import EntropyLearnedHead, inverse_entropy_d2
from phase1.masking.model import two_head_baseline


def test_entropy_ordering_and_clipping():
    p=torch.full((1,36),1/36)
    q=torch.zeros((1,36));q[0,0]=1
    q=q.clamp_min(1e-12);q=q/q.sum(-1,keepdim=True)
    h1=-(p*torch.log(p+1e-8)).sum(-1)
    h2=-(q*torch.log(q+1e-8)).sum(-1)
    assert h1.item()>h2.item()
    assert (1/(h2+1e-8)).item()>(1/(h1+1e-8)).item()
    head=EntropyLearnedHead(g_min=.25,g_max=4)
    x=torch.randn(3,36,128);head(x)
    assert torch.isfinite(head.last_gate).all()
    assert head.last_gate.min()>=.25 and head.last_gate.max()<=4


def test_gate_one_and_inactive_match_ordinary():
    torch.manual_seed(3)
    base=two_head_baseline().eval()
    model=inverse_entropy_d2(strength=0).eval()
    model.load_state_dict(base.state_dict(),strict=True)
    x=torch.randn(2,3,96,96)
    with torch.no_grad():
        expected=base(x);actual=model(x)
        assert torch.equal(expected,actual)
        assert model.layers[0].self_attn.last_gates.shape==(2,2,36,1)
        assert model.layers[0].self_attn.last_entropies.shape==(2,2,36,1)
        for block in model.layers:
            for head in block.self_attn.learned_heads:head.gate_override=1.0
        gate_one=model(x)
    assert torch.equal(expected,gate_one)
    assert actual.shape==(2,2)


def test_finite_gradients_and_attention_rows():
    m=inverse_entropy_d2(detach_gate=True).train()
    x=torch.randn(2,3,96,96)
    y=m(x).sum();y.backward()
    for block in m.layers:
        for head in block.self_attn.learned_heads:
            assert torch.isfinite(head.last_entropy).all()
            assert torch.isfinite(head.last_gate).all()
            assert torch.isfinite(head.last_logits).all()
            assert torch.allclose(head.last_attention.sum(-1),torch.ones_like(head.last_attention.sum(-1)),atol=1e-6)
            for name in ('q_proj','k_proj','v_proj'):
                grad=getattr(head,name).weight.grad
                assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum()>0
