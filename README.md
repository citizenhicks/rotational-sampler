# hicks rotational sampler (standalone)

Standalone version of the hicks rotational sampler extracted from the Entropix project, so it can live independently on GitHub. This repo focuses on the MLX (Apple Silicon) implementation and the entropy/varentropy driven sampling visualizations.

Upstream context: the original local Entropix repo lives here:
`https://github.com/xjdr-alt/entropix-local`

## What this is

- **Rotational sampling**: modifies logits with a Hicks rotation derived from entropy, varentropy, attention entropy, and attention varentropy, then samples adaptively.
- **Visualization-first**: generates interactive HTML plots of entropy/varentropy trajectories and sampler states.
- **Local MLX runtime**: designed for Apple Silicon using `mlx`.

## hicks rotation (math)

Let:

- `H` = logits entropy
- `V` = logits varentropy
- `A` = attention entropy
- `VA` = attention varentropy
- `k` = rotation gain (default `1.4`)

Then:

$$
\\tau = \\sin(HV)\\,\\cos(AVA)
$$

$$
\\tau = \\mathrm{clip}(\\tau, -0.7, 0.7)
$$

$$
\\theta = e^{i(\\pi/2)k\\tau}, \\quad \\tilde{L} = L \\cdot \\theta
$$

Sampling is performed on the rotated logits (real part), using adaptive sampling (`adaptive_sample`) in `entropix/local/mlx/sampler.py`.

## Practical note

In practice, this rotation is a strong alternative to temperature-based sampling: it achieves similar quality while often adding a bit more creative variation compared to traditional samplers.

## Requirements

- Python **3.11+**
- Apple Silicon (MLX)
- Hugging Face access token with permission to download the Llama 3.2 Instruct weights

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

Set your Hugging Face token:

```bash
export TOKEN="YOUR_HF_TOKEN"
```

Optional: choose model size (defaults to 1B):

```bash
export SELECTED_MODEL_SIZE=1B   # or 3B
```

## Run (single prompt)

```bash
python3 -m entropix.local.mlx.main \
  --config.prompt "Which number is larger 9.11 or 9.9? be brief in your response" \
  --config.no-stream \
  --config.debug
```

## Run (batch CSV)

Create a CSV with a `prompts` column (see `entropix/prompts/prompts.csv`), then:

```bash
python3 -m entropix.local.mlx.main \
  --config.csv_file "prompts.csv" \
  --config.stream \
  --config.debug
```

## Outputs

Generated artifacts are written to:

- `entropix/results/` (HTML visualizations + JSON exports)
- `entropix/results/generated_responses_*.csv` for batch runs

## Notes

- Model weights are downloaded via `huggingface_hub` into `entropix/data/<MODEL_SIZE>/` as `.npy` files for MLX.
- The sampler state system is inherited from Entropix, but the **Hicks rotational sampler** is the primary path here (`hicks_sample` in `entropix/local/mlx/sampler.py`).

## License

This repo is a standalone extraction of internal work derived from Entropix. If you publish this, add a license file and verify compatibility with any upstream dependencies and model licenses.
