"""Stable real-speech objectives shared by codec warm-up and joint CA-TCFM."""

from __future__ import annotations

import torch

from tools.catcfm.codec_modules import (
    acoustic_vq_losses,
    clear_codebook_cache,
    codebook_embedding,
)


def encode_latent(model, waveform):
    embeddings = model.encoder(waveform.unsqueeze(1))
    outputs = model.encoder_transformer(
        embeddings.transpose(1, 2), past_key_values=None, return_dict=False
    )
    return model.downsample(outputs[0].transpose(1, 2))


def decode_latent(model, quantized):
    embeddings = model.upsample(quantized)
    outputs = model.decoder_transformer(
        embeddings.transpose(1, 2), past_key_values=None, return_dict=False
    )
    return model.decoder(outputs[0].transpose(1, 2))


def spectral_loss(predicted, target):
    total = predicted.new_tensor(0.0)
    for n_fft in (512, 1024, 2048):
        window = torch.hann_window(n_fft, device=predicted.device)
        left = torch.stft(
            predicted.float(), n_fft, n_fft // 4, window=window,
            return_complex=True, center=True,
        ).abs()
        right = torch.stft(
            target.float(), n_fft, n_fft // 4, window=window,
            return_complex=True, center=True,
        ).abs()
        total = total + (left - right).abs().mean() + (
            torch.log1p(left) - torch.log1p(right)
        ).abs().mean()
    return total / 3


def codec_reconstruction_losses(student, teacher, waveform, mode, initial_codebooks):
    """Compute the 1:1 real-speech preservation path for controlled Mimi adaptation.

    Teacher codes and latents are fixed.  Q0 and the waveform encoder are never
    trainable; only the module groups enabled for ``mode`` receive gradients.
    """
    with torch.no_grad():
        teacher_latent = encode_latent(teacher, waveform)
        teacher_codes = teacher.quantizer.encode(teacher_latent, 16).transpose(0, 1)
        teacher_quantized = teacher.quantizer.decode(teacher_codes)
        teacher_audio = decode_latent(teacher, teacher_quantized)
    clear_codebook_cache(student)
    student_quantized = student.quantizer.decode(teacher_codes)
    student_audio = decode_latent(student, student_quantized)
    length = min(student_audio.shape[-1], waveform.shape[-1])
    predicted = student_audio[..., :length].squeeze(1)
    target = waveform[..., :length]
    teacher_target = teacher_audio[..., :length].squeeze(1)
    waveform_l1 = torch.nn.functional.l1_loss(predicted, target)
    multi_stft = spectral_loss(predicted, target)
    teacher_consistency = torch.nn.functional.l1_loss(predicted, teacher_target)
    quantized_consistency = torch.nn.functional.l1_loss(
        student_quantized, teacher_quantized
    )
    zero = waveform_l1.new_tensor(0.0)
    commitment = codebook_loss = anchor = zero
    if mode in {"rvq", "rvq_decoder"}:
        commitment, codebook_loss = acoustic_vq_losses(
            student, teacher_latent, teacher_codes[:, 1:16], 15
        )
        acoustic = student.quantizer.acoustic_residual_vector_quantizer
        anchor = torch.stack([
            (codebook_embedding(layer.codebook) - initial_codebooks[index]).square().mean()
            for index, layer in enumerate(acoustic.layers[:15])
        ]).mean()
    total = (
        waveform_l1 + multi_stft + 0.1 * teacher_consistency
        + 0.1 * quantized_consistency + 0.1 * commitment
        + 0.1 * codebook_loss + 0.01 * anchor
    )
    return {
        "total": total, "waveform_l1": waveform_l1, "multi_stft": multi_stft,
        "teacher_consistency": teacher_consistency,
        "quantized_consistency": quantized_consistency,
        "commitment": commitment, "codebook": codebook_loss, "anchor": anchor,
    }
