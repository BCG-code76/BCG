# BCG model checkpoint

[Download `model.pkl`](https://huggingface.co/BCG-anonymous/BCG/resolve/main/model.pkl) from [Hugging Face](https://huggingface.co/BCG-anonymous/BCG) and save it as `src/ckpts/model.pkl`. The 1.20 GB checkpoint from training step 6,001 uses the 19-token Prior Condition Encoder (PCE) described in the paper. It produces 16 spatial tokens and 3 color tokens, each with 1,024 features.

## Download and verify

Run these commands from the repository root on Linux. The URL pins [revision `cb78012`](https://huggingface.co/BCG-anonymous/BCG/commit/cb780125c661a74d0a66eaa059e4d4d005b2628c) so the checksum stays valid if the latest checkpoint changes. The final command replaces any existing `src/ckpts/model.pkl` only after verification succeeds.

```bash
mkdir -p src/ckpts
wget -O src/ckpts/model.pkl.part https://huggingface.co/BCG-anonymous/BCG/resolve/cb780125c661a74d0a66eaa059e4d4d005b2628c/model.pkl &&
  echo "a9b142236197f72a30e54ef22ac4d4fbe0e6ae53b7711eec2b5e0fed51afb38f  src/ckpts/model.pkl.part" | sha256sum -c - &&
  mv src/ckpts/model.pkl.part src/ckpts/model.pkl
```

## Inference

The [inference script](../inference.py) loads the PCE weights from `sd_hist_encoder`. Follow the [WLE inference example](../../README.md#inference-on-a-wle-frame) to generate a virtual Indigo Carmine image.
