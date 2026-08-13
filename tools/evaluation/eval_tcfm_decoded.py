import argparse
import csv
import json
import math
import os
import re
import sys
from pathlib import Path

import munch
import torch
import torchaudio
import torchaudio.functional as AF
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from inference import load_model, prepare_sampler_and_processor, save_wav
from tcfm_utils import load_flowhead_adaptation, set_seed

try:
    import whisper
except ImportError:
    whisper = None


def load_conf(path):
    with open(path) as handle:
        return munch.munchify(yaml.safe_load(handle))


def apply_adaptation(model, checkpoint, device):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if "model_trainable_state" in payload:
        missing, unexpected = model.load_state_dict(payload["model_trainable_state"], strict=False)
        model.to(device).eval()
        print(
            f"adaptation={checkpoint} parameterization=end_to_end "
            f"step={payload.get('step')} missing={len(missing)} unexpected={len(unexpected)}",
            flush=True,
        )
        return
    flowhead = model.loss_fn.net
    info = load_flowhead_adaptation(flowhead, payload)
    flowhead.to(device).eval()
    print(
        f"adaptation={checkpoint} parameterization={info['parameterization']} "
        f"step={payload.get('step')} missing={len(info['missing'])} "
        f"unexpected={len(info['unexpected'])}",
        flush=True,
    )


def read_manifest_rows(manifest):
    """Read either the legacy CSV manifests or the fixed JSONL splits."""
    manifest = Path(manifest)
    with manifest.open(newline="") as handle:
        first = handle.read(1)
        handle.seek(0)
        if first == "{":
            return [json.loads(line) for line in handle if line.strip()]
        return list(csv.DictReader(handle))


def load_examples(audio_root, manifest, prefix_sec, future_sec, sr, offset, limit):
    audio_root = Path(audio_root)
    examples = []
    rows = read_manifest_rows(manifest)[offset:]
    for row_index, row in enumerate(rows, start=offset):
        path = audio_root / row["path"]
        if not path.is_file():
            continue
        waveform, sample_rate = torchaudio.load(str(path))
        waveform = waveform.mean(dim=0, keepdim=True)
        if sample_rate != sr:
            waveform = AF.resample(waveform, sample_rate, sr)
        required = int(round((prefix_sec + future_sec) * sr))
        if waveform.shape[-1] < required:
            continue
        waveform = waveform[:, :required]
        sample_id = row["path"].replace("/", "_").replace(".flac", "").replace(".wav", "")
        examples.append((row_index, sample_id, waveform))
        if len(examples) >= limit:
            break
    print(f"manifest={manifest} offset={offset} examples={len(examples)}", flush=True)
    return examples


def normalize_text(text):
    text = (text or "").lower()
    text = re.sub(r"[^a-z0-9' ]+", " ", text)
    return " ".join(text.split())


def edit_distance(reference, hypothesis):
    previous = list(range(len(hypothesis) + 1))
    for row, ref_item in enumerate(reference, start=1):
        current = [row]
        for column, hyp_item in enumerate(hypothesis, start=1):
            current.append(min(current[-1] + 1, previous[column] + 1, previous[column - 1] + (ref_item != hyp_item)))
        previous = current
    return previous[-1]


def word_edit_operations(reference, hypothesis):
    rows, columns = len(reference) + 1, len(hypothesis) + 1
    cost = [[0] * columns for _ in range(rows)]
    operation = [[None] * columns for _ in range(rows)]
    for row in range(1, rows):
        cost[row][0], operation[row][0] = row, "deletion"
    for column in range(1, columns):
        cost[0][column], operation[0][column] = column, "insertion"
    for row in range(1, rows):
        for column in range(1, columns):
            if reference[row - 1] == hypothesis[column - 1]:
                cost[row][column] = cost[row - 1][column - 1]
                operation[row][column] = "match"
                continue
            choices = [
                (cost[row - 1][column - 1] + 1, "substitution"),
                (cost[row - 1][column] + 1, "deletion"),
                (cost[row][column - 1] + 1, "insertion"),
            ]
            cost[row][column], operation[row][column] = min(choices, key=lambda item: item[0])
    counts = {"substitution": 0, "deletion": 0, "insertion": 0}
    row, column = len(reference), len(hypothesis)
    while row or column:
        current = operation[row][column]
        if current == "match":
            row -= 1
            column -= 1
        elif current == "substitution":
            counts[current] += 1
            row -= 1
            column -= 1
        elif current == "deletion":
            counts[current] += 1
            row -= 1
        elif current == "insertion":
            counts[current] += 1
            column -= 1
        else:
            break
    return counts


def error_counts(reference, hypothesis):
    reference = normalize_text(reference)
    hypothesis = normalize_text(hypothesis)
    ref_words = reference.split()
    hyp_words = hypothesis.split()
    ref_chars = list(reference.replace(" ", ""))
    hyp_chars = list(hypothesis.replace(" ", ""))
    operations = word_edit_operations(ref_words, hyp_words)
    reference_word_count = max(len(ref_words), 1)
    return {
        "word_errors": edit_distance(ref_words, hyp_words),
        "reference_words": len(ref_words),
        "char_errors": edit_distance(ref_chars, hyp_chars),
        "reference_chars": len(ref_chars),
        "wer": edit_distance(ref_words, hyp_words) / reference_word_count,
        "cer": edit_distance(ref_chars, hyp_chars) / max(len(ref_chars), 1),
        "word_substitutions": operations["substitution"],
        "word_deletions": operations["deletion"],
        "word_insertions": operations["insertion"],
        "word_substitution_rate": operations["substitution"] / reference_word_count,
        "word_deletion_rate": operations["deletion"] / reference_word_count,
        "word_insertion_rate": operations["insertion"] / reference_word_count,
        "transcript_length_ratio": len(hyp_words) / reference_word_count,
        "asr_failure": int(len(hyp_words) == 0),
    }


def load_whisper(name, cache, device):
    if whisper is None:
        raise RuntimeError("openai-whisper is unavailable")
    return whisper.load_model(name, download_root=cache, device=device)


def safe_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def transcribe(model, waveform, sr, device):
    audio = waveform.squeeze(0).float()
    if sr != 16000:
        audio = AF.resample(audio, sr, 16000)
    audio = whisper.pad_or_trim(audio).to(device)
    mel = whisper.log_mel_spectrogram(audio, n_mels=model.dims.n_mels)
    result = model.decode(mel, whisper.DecodingOptions(language="en", without_timestamps=True))
    text = normalize_text(result.text)
    words = text.split()
    adjacent_repetitions = sum(left == right for left, right in zip(words, words[1:]))
    return {
        "text": text,
        "avg_logprob": safe_float(getattr(result, "avg_logprob", None)),
        "no_speech_prob": safe_float(getattr(result, "no_speech_prob", None)),
        "compression_ratio": safe_float(getattr(result, "compression_ratio", None)),
        "word_count": len(words),
        "unique_word_ratio": len(set(words)) / max(len(words), 1),
        "adjacent_repetition_ratio": adjacent_repetitions / max(len(words) - 1, 1),
    }


def cached_reference_transcript(model, waveform, sr, device, cache_dir, sample_id):
    if cache_dir is None:
        return transcribe(model, waveform, sr, device)
    cache_path = Path(cache_dir) / f"{sample_id}.json"
    if cache_path.is_file():
        with open(cache_path) as handle:
            payload = json.load(handle)
        payload["text"] = normalize_text(payload["text"])
        return payload
    payload = transcribe(model, waveform, sr, device)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_suffix(f".{os.getpid()}.tmp")
    with open(temporary, "w") as handle:
        json.dump(
            {"sample_id": sample_id, "source": "whisper_reference_audio", **payload}, handle
        )
    os.replace(temporary, cache_path)
    return payload


def load_wavlm(device):
    bundle = torchaudio.pipelines.WAVLM_BASE
    return bundle.get_model().to(device).eval(), bundle.sample_rate


def wavlm_embedding(model, waveform, sr, target_sr, device):
    audio = waveform.mean(dim=0, keepdim=True).float()
    if sr != target_sr:
        audio = AF.resample(audio, sr, target_sr)
    with torch.no_grad():
        features, _ = model.extract_features(audio.to(device))
    return features[-1].mean(dim=1).squeeze(0).float().cpu()


def acoustic_metrics(wavlm, wavlm_sr, prompt, continuation, sr, device):
    prompt_embedding = wavlm_embedding(wavlm, prompt, sr, wavlm_sr, device)
    continuation_embedding = wavlm_embedding(wavlm, continuation, sr, wavlm_sr, device)
    return {
        "wavlm_embedding_distance": float(torch.linalg.vector_norm(prompt_embedding - continuation_embedding).item()),
        "wavlm_cosine_similarity": float(
            torch.nn.functional.cosine_similarity(prompt_embedding, continuation_embedding, dim=0).item()
        ),
    }


def boundary_metrics(prompt, continuation, sr, window_sec=0.5):
    window = int(round(window_sec * sr))
    prompt_window = prompt[:, -window:].float()
    future_window = continuation[:, :window].float()
    mfcc = torchaudio.transforms.MFCC(sample_rate=sr, n_mfcc=20)
    prompt_mfcc = mfcc(prompt_window).mean(dim=-1)
    future_mfcc = mfcc(future_window).mean(dim=-1)
    try:
        prompt_f0, prompt_voiced = _pitch(prompt_window, sr)
        future_f0, future_voiced = _pitch(future_window, sr)
        prompt_f0 = prompt_f0[prompt_voiced]
        future_f0 = future_f0[future_voiced]
        f0_jump = (
            abs(float(prompt_f0.mean()) - float(future_f0.mean()))
            if prompt_f0.numel() and future_f0.numel()
            else None
        )
        log_f0_jump = (
            abs(float(prompt_f0.log().mean()) - float(future_f0.log().mean()))
            if prompt_f0.numel() and future_f0.numel()
            else None
        )
    except Exception:
        f0_jump = None
        log_f0_jump = None
    prompt_energy = torch.sqrt(prompt_window.square().mean())
    future_energy = torch.sqrt(future_window.square().mean())
    return {
        "boundary_mfcc_jump": float(torch.linalg.vector_norm(prompt_mfcc - future_mfcc).item()),
        "boundary_f0_jump": f0_jump,
        "boundary_log_f0_jump": log_f0_jump,
        "boundary_energy_jump": float((prompt_energy - future_energy).abs().item()),
    }


def _log_mel(waveform, sr):
    transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=sr,
        n_fft=1024,
        win_length=1024,
        hop_length=240,
        n_mels=80,
        power=2.0,
    )
    return transform(waveform.float()).clamp_min(1e-7).log().squeeze(0)


def _log_energy(waveform, frame_length=480, hop_length=240):
    audio = waveform.mean(dim=0).float()
    if audio.numel() < frame_length:
        audio = torch.nn.functional.pad(audio, (0, frame_length - audio.numel()))
    frames = audio.unfold(0, frame_length, hop_length)
    return torch.sqrt(frames.square().mean(dim=-1).clamp_min(1e-10)).log()


def _difference_error(generated, reference, order):
    for _ in range(order):
        generated = generated[..., 1:] - generated[..., :-1]
        reference = reference[..., 1:] - reference[..., :-1]
    length = min(generated.shape[-1], reference.shape[-1])
    if length == 0:
        return None
    return float((generated[..., :length] - reference[..., :length]).abs().mean().item())


def _pitch(waveform, sr):
    try:
        values = AF.detect_pitch_frequency(waveform.float(), sr).squeeze(0)
    except Exception:
        return torch.empty(0), torch.empty(0, dtype=torch.bool)
    if values.numel() == 0:
        return values, torch.empty(0, dtype=torch.bool)
    log_energy = _log_energy(waveform)
    if log_energy.numel() == 0:
        return values, torch.zeros_like(values, dtype=torch.bool)
    aligned_energy = torch.nn.functional.interpolate(
        log_energy.reshape(1, 1, -1),
        size=values.numel(),
        mode="linear",
        align_corners=False,
    ).reshape(-1)
    # detect_pitch_frequency does not expose a voiced/unvoiced decision. Use
    # a conservative frame-energy gate and report this as a pitch proxy.
    relative_floor = aligned_energy.max() + math.log(0.01)
    absolute_floor = math.log(1e-4)
    voiced = (values > 0) & (aligned_energy > relative_floor) & (aligned_energy > absolute_floor)
    return values, voiced


def decoded_trajectory_metrics(
    reference_prompt,
    generated_prompt,
    generated_future,
    reference_future,
    sr,
    boundary_sec=0.5,
):
    window = int(round(boundary_sec * sr))
    reference_prompt_window = reference_prompt[:, -window:]
    generated_prompt_window = generated_prompt[:, -window:]
    generated_window = generated_future[:, :window]
    reference_window = reference_future[:, :window]

    generated_boundary_mel = _log_mel(
        torch.cat([generated_prompt_window, generated_window], dim=-1), sr
    )
    reference_boundary_mel = _log_mel(
        torch.cat([reference_prompt_window, reference_window], dim=-1), sr
    )
    generated_full_mel = _log_mel(generated_future, sr)
    reference_full_mel = _log_mel(reference_future, sr)

    generated_prompt_mfcc = torchaudio.transforms.MFCC(sample_rate=sr, n_mfcc=20)(
        generated_prompt_window.float()
    ).mean(dim=-1)
    reference_prompt_mfcc = torchaudio.transforms.MFCC(sample_rate=sr, n_mfcc=20)(
        reference_prompt_window.float()
    ).mean(dim=-1)
    generated_mfcc = torchaudio.transforms.MFCC(sample_rate=sr, n_mfcc=20)(generated_window.float()).mean(dim=-1)
    reference_mfcc = torchaudio.transforms.MFCC(sample_rate=sr, n_mfcc=20)(reference_window.float()).mean(dim=-1)
    generated_mfcc_delta = generated_mfcc - generated_prompt_mfcc
    reference_mfcc_delta = reference_mfcc - reference_prompt_mfcc

    generated_boundary_energy = _log_energy(
        torch.cat([generated_prompt_window, generated_window], dim=-1)
    )
    reference_boundary_energy = _log_energy(
        torch.cat([reference_prompt_window, reference_window], dim=-1)
    )
    generated_full_energy = _log_energy(generated_future)
    reference_full_energy = _log_energy(reference_future)

    generated_prompt_f0, generated_prompt_voiced = _pitch(generated_prompt_window, sr)
    reference_prompt_f0, reference_prompt_voiced = _pitch(reference_prompt_window, sr)
    generated_f0, generated_voiced = _pitch(generated_window, sr)
    reference_f0, reference_voiced = _pitch(reference_window, sr)
    pitch_length = min(generated_f0.numel(), reference_f0.numel())
    generated_f0 = generated_f0[:pitch_length]
    reference_f0 = reference_f0[:pitch_length]
    generated_voiced = generated_voiced[:pitch_length]
    reference_voiced = reference_voiced[:pitch_length]
    mutually_voiced = generated_voiced & reference_voiced
    if (
        mutually_voiced.any()
        and generated_prompt_voiced.any()
        and reference_prompt_voiced.any()
    ):
        generated_prompt_anchor = generated_prompt_f0[generated_prompt_voiced].log().mean()
        reference_prompt_anchor = reference_prompt_f0[reference_prompt_voiced].log().mean()
        generated_transition = generated_f0[mutually_voiced].log() - generated_prompt_anchor
        reference_transition = reference_f0[mutually_voiced].log() - reference_prompt_anchor
        boundary_log_f0_error = float(
            (generated_transition - reference_transition).abs().mean().item()
        )
    else:
        boundary_log_f0_error = None
    prompt_pitch_length = min(generated_prompt_voiced.numel(), reference_prompt_voiced.numel())
    mismatch_parts = []
    if prompt_pitch_length:
        mismatch_parts.append(
            generated_prompt_voiced[-prompt_pitch_length:]
            != reference_prompt_voiced[-prompt_pitch_length:]
        )
    if pitch_length:
        mismatch_parts.append(generated_voiced != reference_voiced)
    vuv_mismatch = (
        float(torch.cat(mismatch_parts).float().mean().item()) if mismatch_parts else None
    )

    generated_full_f0, generated_full_voiced = _pitch(generated_future, sr)
    reference_full_f0, reference_full_voiced = _pitch(reference_future, sr)
    full_pitch_length = min(generated_full_f0.numel(), reference_full_f0.numel())
    generated_full_f0 = generated_full_f0[:full_pitch_length]
    reference_full_f0 = reference_full_f0[:full_pitch_length]
    generated_full_voiced = generated_full_voiced[:full_pitch_length]
    reference_full_voiced = reference_full_voiced[:full_pitch_length]
    if full_pitch_length >= 2:
        full_mask = (
            generated_full_voiced[1:]
            & generated_full_voiced[:-1]
            & reference_full_voiced[1:]
            & reference_full_voiced[:-1]
        )
        if full_mask.any():
            generated_motion = generated_full_f0[1:].log() - generated_full_f0[:-1].log()
            reference_motion = reference_full_f0[1:].log() - reference_full_f0[:-1].log()
            f0_movement_error = float((generated_motion[full_mask] - reference_motion[full_mask]).abs().mean().item())
        else:
            f0_movement_error = None
    else:
        f0_movement_error = None

    return {
        "boundary_mfcc_transition_error": float(
            torch.linalg.vector_norm(generated_mfcc_delta - reference_mfcc_delta).item()
        ),
        "boundary_log_f0_transition_error": boundary_log_f0_error,
        "boundary_voiced_unvoiced_mismatch": vuv_mismatch,
        "boundary_generated_prompt_voiced_rate": (
            float(generated_prompt_voiced.float().mean().item())
            if generated_prompt_voiced.numel()
            else None
        ),
        "boundary_reference_prompt_voiced_rate": (
            float(reference_prompt_voiced.float().mean().item())
            if reference_prompt_voiced.numel()
            else None
        ),
        "boundary_generated_voiced_rate": float(generated_voiced.float().mean().item()) if generated_voiced.numel() else None,
        "boundary_reference_voiced_rate": float(reference_voiced.float().mean().item()) if reference_voiced.numel() else None,
        "boundary_pitch_extraction_failure": int(
            not (
                generated_prompt_voiced.any()
                and reference_prompt_voiced.any()
                and generated_voiced.any()
                and reference_voiced.any()
            )
        ),
        "boundary_mel_motion_error": _difference_error(generated_boundary_mel, reference_boundary_mel, 1),
        "boundary_mel_curvature_error": _difference_error(generated_boundary_mel, reference_boundary_mel, 2),
        "boundary_energy_transition_error": _difference_error(generated_boundary_energy, reference_boundary_energy, 1),
        "future_mel_motion_error": _difference_error(generated_full_mel, reference_full_mel, 1),
        "future_mel_curvature_error": _difference_error(generated_full_mel, reference_full_mel, 2),
        "future_f0_movement_error": f0_movement_error,
        "future_energy_movement_error": _difference_error(generated_full_energy, reference_full_energy, 1),
    }


@torch.no_grad()
def fixed_future_semantic_tokens(model, reference, prefix_frames, total_frames, future_heads, device):
    waveform = reference.to(device=device, dtype=torch.bfloat16)
    lengths = torch.ones(1, device=device)
    _, codes = model.gslm_pipeline.ssl_model(waveform, lengths)
    semantic = codes[:, :, 0].long()
    required_steps = total_frames - prefix_frames
    offsets = torch.arange(future_heads, device=device)
    starts = torch.arange(prefix_frames, total_frames, device=device).unsqueeze(1)
    indices = (starts + offsets.unsqueeze(0)).clamp_max(semantic.shape[1] - 1)
    fixed = semantic[:, indices]
    if fixed.shape[1] != required_steps:
        raise ValueError("fixed semantic token length does not match generation length")
    return fixed


def write_rows(path, rows):
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_path", default="checkpoints/flow_slm_1b_extended.bin")
    parser.add_argument("--conf_path", default="conf/1b_extended.yaml")
    parser.add_argument("--lora_ckpt", "--adaptation_ckpt", dest="adaptation_ckpt", default=None)
    parser.add_argument("--method", required=True)
    parser.add_argument("--audio_root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--prefix_sec", type=float, default=3.0)
    parser.add_argument("--future_sec", type=float, default=5.0)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--samples_per_prompt", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--training_seed", type=int, default=0)
    parser.add_argument("--ode_steps", type=int, default=32)
    parser.add_argument(
        "--solver",
        choices=("euler", "midpoint", "heun", "adaptive_heun"),
        default="euler",
    )
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--token_temperature", type=float, default=0.8)
    parser.add_argument("--cfg_scale", type=float, default=0.3)
    parser.add_argument("--topp", type=float, default=0.95)
    parser.add_argument("--penalize_weight", type=float, default=10.0)
    parser.add_argument("--num_quantizers", type=int, default=16)
    parser.add_argument("--whisper_model", default="large-v3-turbo")
    parser.add_argument("--whisper_cache", default=None)
    parser.add_argument("--reference_text_cache", default=None)
    parser.add_argument("--fixed_future_semantics", action="store_true")
    parser.add_argument("--sr", type=int, default=24000)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    (output_dir / "wavs").mkdir(parents=True, exist_ok=True)
    record_dir = output_dir / "records"
    record_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(args.seed)
    conf = load_conf(args.conf_path)
    model = load_model(args, conf, device=device)
    if args.adaptation_ckpt:
        apply_adaptation(model, args.adaptation_ckpt, device)
    model.eval()
    sampler, processor = prepare_sampler_and_processor(model, conf, args, device=device)
    asr = load_whisper(args.whisper_model, args.whisper_cache, device)
    wavlm, wavlm_sr = load_wavlm(device)
    examples = load_examples(
        args.audio_root,
        args.manifest,
        args.prefix_sec,
        args.future_sec,
        args.sr,
        args.offset,
        args.limit,
    )
    eos_token = 2048 + conf.model.n_special_tokens - 1 if getattr(conf.optimizer, "token_loss_weight", 0) > 0 else None
    prefix_samples = int(round(args.prefix_sec * args.sr))
    end_samples = int(round((args.prefix_sec + args.future_sec) * args.sr))
    rows = []
    for absolute_index, sample_id, reference in examples:
        prompt = reference[:, :prefix_samples]
        reference_future = reference[:, prefix_samples:end_samples]
        prompt_features = processor.get_ssl_feats(prompt, args.prefix_sec, duplicate=1).to(torch.bfloat16)
        total_frames = round((args.prefix_sec + args.future_sec) * 12.5 / conf.model.reduction_factor)
        fixed_tokens = None
        if args.fixed_future_semantics:
            fixed_tokens = fixed_future_semantic_tokens(
                model,
                reference,
                prompt_features.shape[1],
                total_frames,
                int(conf.model.extra_future_tokens),
                device,
            )
        for sample_index in range(args.samples_per_prompt):
            row_id = f"{sample_id}_{sample_index:04d}"
            record_path = record_dir / f"{row_id}.json"
            if record_path.is_file():
                with open(record_path) as handle:
                    rows.append(json.load(handle))
                print(f"skip_completed={row_id}", flush=True)
                continue
            sample_seed = args.seed + absolute_index * 1009 + sample_index
            set_seed(sample_seed)
            with torch.no_grad():
                samples, stop_steps = sampler.sample(
                    batch_size=1,
                    min_len=args.prefix_sec + args.future_sec,
                    max_len=args.prefix_sec + args.future_sec,
                    ode_steps=args.ode_steps,
                    token_temperature=args.token_temperature,
                    temperature=args.temperature,
                    prompts=prompt_features,
                    solver=args.solver,
                    eos_aux_token=eos_token,
                    cfg_scale=args.cfg_scale,
                    topp=args.topp,
                    penalize_silence=True,
                    penalize_weight=args.penalize_weight,
                    fixed_future_tokens=fixed_tokens,
                )
            samples = processor.unmerge_and_unnormalize(samples)
            generated = processor.batch_vocoding(samples, stop_steps, args.num_quantizers)[0].cpu()
            generated = generated[:, :end_samples]
            generated_prompt = generated[:, :prefix_samples]
            generated_future = generated[:, prefix_samples:end_samples]
            wav_path = output_dir / "wavs" / f"{row_id}.wav"
            save_wav(generated, str(wav_path), processor.sample_rate)
            reference_asr = cached_reference_transcript(
                asr,
                reference_future,
                args.sr,
                device,
                args.reference_text_cache,
                sample_id,
            )
            generated_asr = transcribe(asr, generated_future, processor.sample_rate, device)
            reference_text = reference_asr["text"]
            generated_text = generated_asr["text"]
            edit_metrics = error_counts(reference_text, generated_text)
            if args.fixed_future_semantics:
                protocol_metrics = {
                    "oracle_semantic_wer": edit_metrics["wer"],
                    "oracle_semantic_cer": edit_metrics["cer"],
                }
            else:
                protocol_metrics = {
                    "suffix_reference_wer": edit_metrics["wer"],
                    "suffix_reference_cer": edit_metrics["cer"],
                }
            row = {
                "sample_id": row_id,
                "prompt_id": sample_id,
                "method": args.method,
                "base_checkpoint": str(Path(args.ckpt_path).resolve()),
                "adaptation_checkpoint": (
                    str(Path(args.adaptation_ckpt).resolve()) if args.adaptation_ckpt else ""
                ),
                "conditioning_protocol": "fixed_future_semantics" if args.fixed_future_semantics else "free_continuation",
                "training_seed": args.training_seed,
                "inference_seed": sample_seed,
                "dataset_split": Path(args.manifest).stem,
                "prompt_duration_sec": args.prefix_sec,
                "continuation_duration_sec": args.future_sec,
                "ode_solver": args.solver,
                "ode_steps": args.ode_steps,
                "acoustic_temperature": args.temperature,
                "semantic_temperature": args.token_temperature,
                "top_p": args.topp,
                "cfg_scale": args.cfg_scale,
                "wav_path": str(wav_path),
                "reference_future_text": reference_text,
                "reference_future_text_source": reference_asr.get(
                    "source", "legacy_reference_cache"
                ),
                "generated_future_text": generated_text,
                "generated_asr_avg_logprob": generated_asr.get("avg_logprob"),
                "generated_asr_no_speech_prob": generated_asr.get("no_speech_prob"),
                "generated_asr_compression_ratio": generated_asr.get("compression_ratio"),
                "generated_asr_unique_word_ratio": generated_asr.get("unique_word_ratio"),
                "generated_asr_adjacent_repetition_ratio": generated_asr.get("adjacent_repetition_ratio"),
                # Legacy wer/cer columns are retained so historical aggregators
                # remain usable. Use the protocol-specific names in new tables.
                **edit_metrics,
                **protocol_metrics,
                **acoustic_metrics(wavlm, wavlm_sr, prompt, generated_future, args.sr, device),
                **boundary_metrics(generated_prompt, generated_future, args.sr),
                **decoded_trajectory_metrics(
                    prompt,
                    generated_prompt,
                    generated_future,
                    reference_future,
                    args.sr,
                ),
            }
            if fixed_tokens is not None:
                row["conditioning_semantic_tokens"] = json.dumps(
                    fixed_tokens.squeeze(0).detach().cpu().tolist(), separators=(",", ":")
                )
            rows.append(row)
            temporary_record = record_path.with_suffix(f".{os.getpid()}.tmp")
            with open(temporary_record, "w") as handle:
                json.dump(row, handle, indent=2, sort_keys=True)
            os.replace(temporary_record, record_path)
            label = "oracle_semantic_wer" if args.fixed_future_semantics else "suffix_reference_wer"
            print(f"sample={row_id} {label}={row[label]:.4f}", flush=True)
    write_rows(output_dir / "per_sample_metrics.csv", rows)
    with open(output_dir / "run_config.json", "w") as handle:
        run_config = vars(args).copy()
        run_config["metric_interpretation"] = (
            "WER/CER measure controlled acoustic realization under fixed ground-truth semantics."
            if args.fixed_future_semantics
            else "Suffix-reference WER/CER measure agreement with one recorded future, not open-ended intelligibility."
        )
        json.dump(run_config, handle, indent=2, sort_keys=True)
    print(f"output={output_dir} samples={len(rows)}", flush=True)


if __name__ == "__main__":
    main()
