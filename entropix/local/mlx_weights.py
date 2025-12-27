import os
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional

import numpy as np
import ml_dtypes  # noqa: F401
import mlx.core as mx
from huggingface_hub import snapshot_download
from safetensors.numpy import load_file

from entropix.local.config import MODEL_CONFIGS, MODEL_IDS, MODEL_PATHS, ModelConfig


def translate_key(in_key: str) -> str:
    out_key = in_key.replace('.weight', '')
    if out_key.startswith('model.'):
        out_key = out_key.replace('model.', '')
        if out_key.endswith('input_layernorm'):
            out_key = out_key.replace('input_layernorm', 'attention_norm')
        elif out_key.endswith('mlp.down_proj'):
            out_key = out_key.replace('mlp.down_proj', 'feed_forward.w2')
        elif out_key.endswith('mlp.gate_proj'):
            out_key = out_key.replace('mlp.gate_proj', 'feed_forward.w1')
        elif out_key.endswith('mlp.up_proj'):
            out_key = out_key.replace('mlp.up_proj', 'feed_forward.w3')
        elif out_key.endswith('post_attention_layernorm'):
            out_key = out_key.replace('post_attention_layernorm', 'ffn_norm')
        elif out_key.endswith('self_attn.k_proj'):
            out_key = out_key.replace('self_attn.k_proj', 'attention.wk')
        elif out_key.endswith('self_attn.o_proj'):
            out_key = out_key.replace('self_attn.o_proj', 'attention.wo')
        elif out_key.endswith('self_attn.q_proj'):
            out_key = out_key.replace('self_attn.q_proj', 'attention.wq')
        elif out_key.endswith('self_attn.v_proj'):
            out_key = out_key.replace('self_attn.v_proj', 'attention.wv')
        elif out_key.endswith('down_proj'):
            out_key = out_key.replace('down_proj', 'w2')
        elif out_key.endswith('gate_proj'):
            out_key = out_key.replace('gate_proj', 'w1')
        elif out_key.endswith('up_proj'):
            out_key = out_key.replace('up_proj', 'w3')
        elif out_key == 'embed_tokens':
            out_key = 'tok_embeddings'
        elif out_key == 'norm':
            out_key = 'norm'
        elif out_key == 'embed_tokens':
            out_key = 'tok_embeddings'
        elif out_key == 'lm_head':
            out_key = 'output'
        else:
            print(f"Don't know how to handle {in_key=}")
    else:
        print(f"Don't know how to handle {in_key=}")
    return f'{out_key}.weight'


def reverse_permute(tensor: np.ndarray, config: ModelConfig, is_kv: bool = False) -> np.ndarray:
    """
    Reverse permute operation with adaptive dimensions based on model size and weight type.

    Args:
        tensor: Input tensor to be permuted
        config: ModelConfig object containing model parameters
        is_kv: Boolean flag indicating if the tensor is for key/value weights

    Returns:
        np.ndarray: Permuted tensor
    """
    if is_kv:
        n_heads = config.n_kv_heads
        dim1 = (config.dim // config.n_heads) * config.n_kv_heads
    else:
        n_heads = config.n_heads
        dim1 = config.dim

    dim2 = config.dim

    return tensor.reshape(n_heads, 2, dim1 // n_heads // 2, dim2).transpose(0, 2, 1, 3).reshape(dim1, dim2)


def _iter_safetensors(snapshot_dir: Path) -> List[Path]:
    return sorted(snapshot_dir.rglob("*.safetensors"))


def download_weights_mlx(model_id: str, out_dir: Optional[Path] = None) -> None:
    """Download and save weights in NumPy format for MLX loading."""
    if model_id not in MODEL_PATHS:
        raise ValueError(f"Invalid model size: {model_id}. Choose from: {list(MODEL_PATHS.keys())}")

    out_dir = Path(MODEL_PATHS[model_id]) if out_dir is None else out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if any(out_dir.glob("*.npy")):
        return

    token = os.environ.get("TOKEN")
    if not token:
        raise ValueError("TOKEN environment variable is not set")

    snapshot_dir = Path(
        snapshot_download(
            repo_id=MODEL_IDS[model_id],
            token=token,
            allow_patterns=["*.safetensors"],
        )
    )

    config = MODEL_CONFIGS[model_id]

    for safetensors_path in _iter_safetensors(snapshot_dir):
        try:
            tensors: Dict[str, np.ndarray] = load_file(safetensors_path)
        except TypeError as exc:
            if "bfloat16" in str(exc):
                raise RuntimeError(
                    "Failed to load bfloat16 tensors. Ensure ml-dtypes is installed."
                ) from exc
            raise
        has_lm_head = "lm_head.weight" in tensors
        for hf_name, param in tensors.items():
            name = translate_key(hf_name)

            if (out_dir / f"{name}.npy").exists():
                continue

            param = np.asarray(param)
            if name.endswith("wq.weight"):
                param = reverse_permute(param, config, is_kv=False)
            elif name.endswith("wk.weight"):
                param = reverse_permute(param, config, is_kv=True)

            np.save(out_dir / f"{name}.npy", param)

        if not has_lm_head and (out_dir / "output.weight.npy").exists() is False:
            tok_path = out_dir / "tok_embeddings.weight.npy"
            if tok_path.exists():
                tok = np.load(tok_path, allow_pickle=False)
                np.save(out_dir / "output.weight.npy", tok)


class LayerWeights(NamedTuple):
    wq: mx.array
    wk: mx.array
    wv: mx.array
    wo: mx.array
    w1: mx.array
    w2: mx.array
    w3: mx.array
    ffn_norm: mx.array
    attention_norm: mx.array


class XfmrWeights(NamedTuple):
    tok_embeddings: mx.array
    norm: mx.array
    output: mx.array
    layer_weights: List[LayerWeights]


def load_weights_mx(model_id: str, ckpt_dir: Optional[Path] = None) -> XfmrWeights:
    """Load weights in MLX format."""
    if model_id not in MODEL_PATHS:
        raise ValueError(f"Invalid model size. Choose from: {list(MODEL_PATHS.keys())}")

    ckpt_dir = Path(MODEL_PATHS[model_id]) if ckpt_dir is None else ckpt_dir
    if not any(ckpt_dir.glob("*.npy")):
        download_weights_mlx(model_id, ckpt_dir)

    config = MODEL_CONFIGS[model_id]
    n_layers = config.n_layers
    w: Dict[str, mx.array] = {}
    layer_weights: List[LayerWeights] = []

    for file in ckpt_dir.glob("*.npy"):
        name = ".".join(file.name.split(".")[:-1])
        np_weight = np.load(file, allow_pickle=False)
        if np_weight.dtype.kind == "V" and np_weight.itemsize == 2:
            np_weight = np_weight.view(ml_dtypes.bfloat16).astype(np.float16)
        w[name] = mx.array(np_weight, dtype=mx.bfloat16)

    for i in range(n_layers):
        layer_weights.append(
            LayerWeights(
                wq=w[f"layers.{i}.attention.wq.weight"],
                wk=w[f"layers.{i}.attention.wk.weight"],
                wv=w[f"layers.{i}.attention.wv.weight"],
                wo=w[f"layers.{i}.attention.wo.weight"],
                w1=w[f"layers.{i}.feed_forward.w1.weight"],
                w2=w[f"layers.{i}.feed_forward.w2.weight"],
                w3=w[f"layers.{i}.feed_forward.w3.weight"],
                ffn_norm=w[f"layers.{i}.ffn_norm.weight"],
                attention_norm=w[f"layers.{i}.attention_norm.weight"],
            )
        )

    return XfmrWeights(
        tok_embeddings=w["tok_embeddings.weight"],
        norm=w["norm.weight"],
        output=w["output.weight"],
        layer_weights=layer_weights,
    )
