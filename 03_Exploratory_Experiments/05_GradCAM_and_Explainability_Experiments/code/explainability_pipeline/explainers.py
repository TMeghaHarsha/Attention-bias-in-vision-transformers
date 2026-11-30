"""Explainability methods for the BTP ViT classifier.

Every method returns raw signed values separately from its display map. SS-CAM
variants are classifier adaptations: the detector's per-instance target is
replaced with an explicit class logit, and its feature tensor is the 6x6
post-transformer representation consumed by the existing CNN head.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from time import perf_counter
from typing import Any, Optional

import torch
import torch.nn.functional as F


@dataclass
class Explanation:
    method: str
    target_class: int
    raw: torch.Tensor
    positive: torch.Tensor
    negative: torch.Tensor
    normalized: torch.Tensor
    negative_normalized: torch.Tensor
    runtime_seconds: float
    forward_passes: int
    backward_passes: int
    valid: bool
    config: dict[str, Any] = field(default_factory=dict)


def _forward(model, image, mask=None, saliency=None):
    if getattr(model, "mode", "plain") != "plain":
        result = model(image, saliency=saliency)
    else:
        result = model(image, mask=mask) if getattr(model, "num_mask_heads", 0) else model(image)
    return result[0] if isinstance(result, tuple) else result


def _feature(model, image, target, mask=None, saliency=None):
    """Capture spatialized final normalized transformer tokens with a hook."""
    target_layer = getattr(model, "norm", None)
    if target_layer is None:
        raise TypeError("Model must expose the final token LayerNorm as model.norm")
    capture: list[torch.Tensor] = []
    hook = target_layer.register_forward_hook(lambda _m, _i, out: capture.append(out))
    try:
        logits = _forward(model, image, mask, saliency)
    finally:
        hook.remove()
    if len(capture) != 1:
        raise RuntimeError("Failed to capture model.norm output")
    tokens = capture[0]
    tokens.retain_grad()
    b, n, c = tokens.shape
    grid = int(n**0.5)
    if grid * grid != n:
        raise ValueError(f"Token count {n} is not a square grid")
    spatial = tokens.transpose(1, 2).reshape(b, c, grid, grid)
    return logits, tokens, spatial


def _resize_and_norm(raw: torch.Tensor, size: tuple[int, int]):
    raw = torch.nan_to_num(raw)
    pos = raw.clamp_min(0)
    neg = (-raw).clamp_min(0)
    display = F.interpolate(pos, size=size, mode="bilinear", align_corners=False)
    lo = display.amin(dim=(-2, -1), keepdim=True)
    hi = display.amax(dim=(-2, -1), keepdim=True)
    display = torch.where(hi > lo, (display - lo) / (hi - lo).clamp_min(1e-12), torch.zeros_like(display))
    neg_display = F.interpolate(neg, size=size, mode="bilinear", align_corners=False)
    nlo=neg_display.amin(dim=(-2,-1),keepdim=True); nhi=neg_display.amax(dim=(-2,-1),keepdim=True)
    neg_display=torch.where(nhi>nlo,(neg_display-nlo)/(nhi-nlo).clamp_min(1e-12),torch.zeros_like(neg_display))
    return pos, neg, display, neg_display


def _result(method, target, raw, image, start, fwd, bwd, config):
    pos, neg, norm, neg_norm = _resize_and_norm(raw, image.shape[-2:])
    return Explanation(method, int(target), raw.detach(), pos.detach(), neg.detach(),
                       norm.detach(), neg_norm.detach(), perf_counter() - start, fwd, bwd,
                       bool(torch.isfinite(raw).all()), config)


def gradcam_pp_alpha(activations: torch.Tensor, gradients: torch.Tensor, epsilon: float = 1e-8):
    """Practical Grad-CAM++ gradient-power coefficients for NCHW features."""
    g2=gradients.square();g3=gradients.pow(3)
    denom=(2.0*g2+(activations*g3).sum(dim=(-2,-1),keepdim=True)).clamp_min(epsilon)
    return g2/denom


def gradcam_pp(model, image, target_class: int, *, mask=None, saliency=None, epsilon=1e-8):
    """Grad-CAM++ weights using the standard positive derivative weighting."""
    start = perf_counter(); model.eval(); model.zero_grad(set_to_none=True)
    logits, tokens, a = _feature(model, image, target_class, mask, saliency)
    score = logits[:, target_class].sum()
    # exp(logit) supplies the smooth score transform used by practical
    # Grad-CAM++ implementations; logits themselves are retained for targets.
    grad = torch.autograd.grad(torch.exp(score), tokens, create_graph=False)[0]
    grad = grad.transpose(1, 2).reshape_as(a)
    grad = torch.nan_to_num(grad)
    alpha = gradcam_pp_alpha(a, grad, epsilon)
    weights = (alpha * grad.clamp_min(0)).sum(dim=(-2, -1), keepdim=True)
    raw = (weights * a).sum(dim=1, keepdim=True).clamp_min(0)
    return _result("gradcam++", target_class, raw, image, start, 1, 1,
                   {"target_layer":"model.norm -> 6x6 tokens", "score_transform":"exp(target logit)", "epsilon":epsilon})


def _ss_cam(model, image, target_class, *, mask=None, saliency=None, plus=False, epsilon=1e-8):
    start = perf_counter(); model.eval(); model.zero_grad(set_to_none=True)
    logits, tokens, a = _feature(model, image, target_class, mask, saliency)
    # For classification, the detector's instance/class score is replaced by
    # the explicitly selected class logit. First-order SS-CAM uses GAP weights;
    # SS-CAM++ uses Grad-CAM++ weighted-combination channel weights.
    grad = torch.autograd.grad(logits[:, target_class].sum(), tokens, create_graph=False)[0]
    grad = grad.transpose(1, 2).reshape_as(a)
    grad = torch.nan_to_num(grad)
    if plus:
        alpha = gradcam_pp_alpha(a, grad, epsilon)
        weights = (alpha * grad.clamp_min(0)).sum(dim=(-2,-1), keepdim=True)
    else:
        weights = grad.mean(dim=(-2,-1), keepdim=True)
    # Paper's spatial map: normalized absolute gradient magnitude per channel.
    space = grad.abs() / grad.abs().amax(dim=(-2,-1), keepdim=True).clamp_min(epsilon)
    raw = ((weights * a) * space).sum(dim=1, keepdim=True).clamp_min(0)
    name = "ss-gradcam++-classifier-adaptation" if plus else "ss-gradcam-classifier-adaptation"
    return _result(name, target_class, raw, image, start, 1, 1,
                   {"target_layer":"model.norm -> 6x6 tokens", "space_map":"abs(gradient)/spatial max per channel", "target":"explicit class logit", "epsilon":epsilon})


def ss_gradcam(model, image, target_class: int, *, mask=None, saliency=None, epsilon=1e-8):
    return _ss_cam(model, image, target_class, mask=mask, saliency=saliency, epsilon=epsilon)


def ss_gradcam_pp(model, image, target_class: int, *, mask=None, saliency=None, epsilon=1e-8):
    return _ss_cam(model, image, target_class, mask=mask, saliency=saliency, plus=True, epsilon=epsilon)


def hirescam(model, image, target_class: int, *, mask=None, saliency=None, epsilon=1e-8):
    """HiResCAM at the final CNN feature map before global average pooling.

    For the BTP classifier, eval-mode dropout is identity and this feature map
    feeds GAP then one linear layer, matching the paper's CNN theorem setting.
    """
    start=perf_counter(); model.eval(); model.zero_grad(set_to_none=True)
    classifier=getattr(model,"cnn_classifier",None)
    target_layer=getattr(classifier,"relu2",None)
    if target_layer is None:
        raise TypeError("HiResCAM requires cnn_classifier.relu2 as its final spatial feature map")
    capture=[]
    hook=target_layer.register_forward_hook(lambda _m,_i,out: capture.append(out))
    try:
        logits=_forward(model,image,mask,saliency)
    finally:
        hook.remove()
    if isinstance(logits,tuple): logits=logits[0]
    if len(capture)!=1: raise RuntimeError("Failed to capture final CNN feature map")
    activations=capture[0]
    grad=torch.autograd.grad(logits[:,target_class].sum(),activations,create_graph=False)[0]
    raw=(activations*grad).sum(dim=1,keepdim=True)
    return _result("hirescam-final-cnn-feature",target_class,raw,image,start,1,1,
                   {"target_layer":"cnn_classifier.relu2 output", "formula":"sum_channels(activation*gradient)",
                    "theoretical_guarantee":True,"condition":"eval-mode dropout is identity; final feature map -> GAP -> one linear layer", "epsilon":epsilon})


def integrated_gradients(model, image, target_class: int, *, mask=None,
                         baseline: Optional[torch.Tensor] = None, steps=64, chunk_size=16):
    if steps < 1 or chunk_size < 1:
        raise ValueError("steps and chunk_size must be positive")
    start = perf_counter(); model.eval(); model.zero_grad(set_to_none=True)
    x = image.detach()
    base = torch.zeros_like(x) if baseline is None else baseline.to(device=x.device, dtype=x.dtype)
    if base.shape != x.shape:
        raise ValueError("baseline must have the same shape as image")
    delta = x - base
    accumulated = torch.zeros_like(x)
    fwd = bwd = 0
    # Midpoint Riemann sum, chunked to cap activation memory.
    alphas = (torch.arange(steps, device=x.device, dtype=x.dtype) + 0.5) / steps
    for first in range(0, steps, chunk_size):
        aa = alphas[first:first+chunk_size]
        batch = (base + aa[:, None, None, None] * delta).requires_grad_(True)
        logits = _forward(model, batch, mask=None if mask is None else mask.expand(len(aa), -1))
        score = logits[:, target_class].sum()
        grad = torch.autograd.grad(score, batch)[0]
        accumulated += grad.detach().sum(dim=0, keepdim=True)
        # Count single-example-equivalent evaluations, not batched Python calls.
        fwd += len(aa); bwd += len(aa)
    raw_rgb = delta * (accumulated / steps)
    # Preserve signed per-channel input attribution, aggregate channels for maps.
    raw = raw_rgb.sum(dim=1, keepdim=True)
    with torch.no_grad():
        score_x = _forward(model, x, mask)[:, target_class]
        score_b = _forward(model, base, mask)[:, target_class]
    completeness = float((raw.sum() - (score_x-score_b).sum()).abs().item())
    result = _result("integrated-gradients", target_class, raw, image, start, fwd+2, bwd,
                     {"baseline":"zero in normalized input space", "steps":steps, "quadrature":"midpoint", "chunk_size":chunk_size,
                      "completeness_error":completeness, "input_rgb_attribution":raw_rgb.detach().cpu().tolist() if raw.numel() < 0 else None})
    return result


def vx_code_classifier(model, image, target_class: int, *, mask=None, patches_per_step=1,
                       candidate_limit=12, baseline_value=0.0):
    """Greedy classifier adaptation inspired by VX-CODE (not original VX-CODE).

    Retains patch-set greedy selection and optional pairwise bundles. The reward
    is the explicit target-class logit. Restricting the candidate set is a
    runtime control and is recorded. ``patches_per_step=2`` evaluates all pairs
    among at most candidate_limit patches at each selection iteration.
    """
    if patches_per_step not in (1,2): raise ValueError("patches_per_step must be 1 or 2")
    start=perf_counter(); model.eval(); x=image.detach(); h,w=x.shape[-2:]
    gh,gw=getattr(model,"grid",6),getattr(model,"grid",6)
    ph,pw=h//gh,w//gw; n=gh*gw
    base=torch.full_like(x,float(baseline_value)); selected=[]; raw=torch.zeros((1,1,gh,gw),device=x.device)
    def paint(indices):
        canvas=base.clone()
        for idx in indices:
            row,col=divmod(idx,gw); canvas[:,:,row*ph:(row+1)*ph,col*pw:(col+1)*pw]=x[:,:,row*ph:(row+1)*ph,col*pw:(col+1)*pw]
        return canvas
    # Match the paper's patch-selection restriction: rank by singleton
    # coalition reward impact, then exhaustively combine only the top-m.
    singleton_batch=torch.cat([paint([idx]) for idx in range(n)],dim=0)
    with torch.no_grad(): singleton_scores=_forward(model,singleton_batch,None if mask is None else mask.expand(n,-1))[:,target_class]
    cand=torch.topk(singleton_scores,min(candidate_limit,n)).indices.tolist()
    fwd=n
    with torch.no_grad(): current_score=float(_forward(model,base,mask)[0,target_class])
    fwd+=1; bwd=0
    while len(selected)<len(cand):
        remaining=[i for i in cand if i not in selected]
        size=min(patches_per_step,len(remaining))
        import itertools
        bundles=list(itertools.combinations(remaining,size))
        if not bundles: break
        batch=torch.cat([paint(selected+list(bundle)) for bundle in bundles],dim=0)
        with torch.no_grad(): values=_forward(model,batch,None if mask is None else mask.expand(len(batch),-1))[:,target_class]
        fwd += len(bundles)
        best=int(values.argmax())
        chosen=bundles[best]
        # Align patch order inside the chosen bundle by evaluating each
        # sequential coalition, as the reference implementation does.
        permutations=list(itertools.permutations(chosen)); aligned=[]
        for order in permutations:
            rewards=[]
            for j in range(1,len(order)+1):
                with torch.no_grad(): value=float(_forward(model,paint(selected+list(order[:j])),mask)[0,target_class])
                fwd+=1; rewards.append(value)
            aligned.append((sum(rewards),order,rewards))
        _,order,rewards=max(aligned,key=lambda item:item[0])
        previous=current_score
        for idx,value in zip(order,rewards):
            marginal=value-previous
            selected.append(idx); row,col=divmod(idx,gw); raw[0,0,row,col]=marginal
            previous=value
        current_score=previous
    # Include original pixel resolution raw attribution with greedy patch scores
    raw=F.interpolate(raw,size=(h,w),mode="nearest")
    return _result("vx-code-classifier-adaptation",target_class,raw,image,start,fwd,bwd,
                   {"reward":"target class logit of partial reconstruction", "mode":"insertion", "patches_per_step":patches_per_step,
                    "candidate_limit":candidate_limit,"candidate_scoring":"singleton insertion target-logit reward; top-m", "bundle_alignment":"exhaustive within-bundle sequence, maximize cumulative coalition reward", "candidates":cand,"selected_order":selected,
                    "baseline":"constant normalized-space 0", "note":"adaptation, not original detector VX-CODE"})
