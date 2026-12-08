# Adapted from DiffSynth-Studio (https://github.com/modelscope/DiffSynth-Studio) and Wan2.2 (https://github.com/Wan-Video/Wan2.2), Apache-2.0.
# Modified for VR4WAM; see THIRD_PARTY_NOTICES.md.
import torch


def create_custom_forward(module):
    def custom_forward(*inputs, **kwargs):
        return module(*inputs, **kwargs)
    return custom_forward


def gradient_checkpoint_forward(
    model,
    use_gradient_checkpointing,
    *args,
    **kwargs,
):
    if use_gradient_checkpointing:
        model_output = torch.utils.checkpoint.checkpoint(
            create_custom_forward(model),
            *args,
            **kwargs,
            use_reentrant=False,
        )
    else:
        model_output = model(*args, **kwargs)
    return model_output
