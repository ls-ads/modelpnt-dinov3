"""DINOv3 ViT-L/16 conditioning as used by the TRELLIS.2 512 and 1024 pipelines."""
from profiles import verify_file

MODEL = "facebook/dinov3-vitl16-pretrain-lvd1689m"
REVISION = "ea8dc2863c51be0a264bab82070e3e8836b02d51"
WEIGHT = "dcb2e45127cccbf1601e5f42fef165eea275c8e5213197e8dcf3f48822718179"


def load(root, profile):
    import hashlib
    import torch
    from transformers import DINOv3ViTConfig, DINOv3ViTModel
    from safetensors.torch import load_file

    raw = (root/"config.json").read_bytes()
    if hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest() != "ab2a8b183fd4fd5213e9898a7f499c7c857b1a86":
        raise ValueError("unexpected configuration")
    path = verify_file(root/"model.safetensors", WEIGHT)
    config = DINOv3ViTConfig.from_json_file(str(root/"config.json"))
    model = DINOv3ViTModel(config)
    model.load_state_dict(load_file(str(path)), strict=True)
    return features(model, profile)


def features(model, profile):
    import torch
    model.eval().cuda()
    sample = torch.randn(profile.batch, 3, profile.image_size, profile.image_size, device="cuda")

    class Features(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net = model
            cos, sin = model.rope_embeddings(sample)
            self.register_buffer("cos", cos)
            self.register_buffer("sin", sin)

        def forward(self, x):
            x = x.to(self.net.embeddings.patch_embeddings.weight.dtype)
            h = self.net.embeddings(x, bool_masked_pos=None)
            for layer in self.net.layer:
                h = layer(h, position_embeddings=(self.cos, self.sin))
            return torch.nn.functional.layer_norm(h.float(), (1024,))

    wrapper = Features()
    with torch.no_grad():
        # The pinned upstream path omits the final affine model norm.
        hidden = model.embeddings(sample, bool_masked_pos=None)
        pos = model.rope_embeddings(sample)
        for layer in model.layer:
            hidden = layer(hidden, position_embeddings=pos)
        expected = torch.nn.functional.layer_norm(hidden, (1024,))
        if expected.shape != (profile.batch, profile.tokens, 1024):
            raise ValueError("unexpected encoder token shape")
        torch.testing.assert_close(wrapper(sample), expected)
    return wrapper, [(sample,), (sample.flip(-1).contiguous(),)]


def convert(model, profile):
    import torch
    if profile.precision == "fp32":
        return model.float()
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}[profile.precision]

    class Projection(torch.nn.Module):
        def __init__(self, op):
            super().__init__()
            self.op = op.to(dtype=dtype)

        def forward(self, x):
            return self.op(x.to(dtype)).float()

    # Preserve the residual stream, normalization, positional encoding and
    # patch convolution in FP32. Only cast inputs to the linear projections.
    for layer in model.net.layer:
        for parent in list(layer.modules()):
            for name, child in list(parent.named_children()):
                if isinstance(child, torch.nn.Linear):
                    setattr(parent, name, Projection(child))
    if profile.attention == "fp16":
        configure_attention(model, fused=False)
    return model.eval()


def configure_attention(model, *, fused):
    """Keep native projections and rotary math. Replace only the attention core."""
    import torch
    from torch.nn import functional as F
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    class MultiHead(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q, k, v):
            def heads(x):
                return x.reshape(x.shape[0], x.shape[1], 16, 64).transpose(1, 2)
            return F.scaled_dot_product_attention(heads(q), heads(k), heads(v)).transpose(1, 2).flatten(2)

        @staticmethod
        def symbolic(g, q, k, v):
            result = g.op("com.microsoft::MultiHeadAttention", q, k, v, num_heads_i=16)
            return result.setType(q.type())

    def attention(module, query, key, value, attention_mask, dropout=0., scaling=None,
                  is_causal=False, **kwargs):
        if (attention_mask is not None or dropout != 0. or is_causal or scaling != .125
                or query.shape[1] != 16 or query.shape[-1] != 64
                or key.shape != query.shape or value.shape != query.shape):
            raise ValueError("unsupported DINOv3 attention")
        q, k, v = query.half(), key.half(), value.half()
        if fused:
            out = MultiHead.apply(*(x.transpose(1, 2).flatten(2) for x in (q,k,v)))
            out = out.reshape(query.shape[0], query.shape[2], 16, 64)
        else:
            out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2)
        return out.float().contiguous(), None

    name = "modelpnt_dinov3_mha" if fused else "modelpnt_dinov3_half"
    ALL_ATTENTION_FUNCTIONS[name] = attention
    model.net.config._attn_implementation = name
    return model
