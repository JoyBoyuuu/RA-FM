#!/usr/bin/env python3
"""Package paired Base Flow-SLM and TCFM continuations for an oral demo."""

import argparse
import csv
import html
import json
from pathlib import Path

import torch
import torchaudio
import torchaudio.functional as AF


def read_csv(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def load_mono(path, target_sr):
    waveform, sample_rate = torchaudio.load(str(path))
    waveform = waveform.mean(dim=0, keepdim=True)
    if sample_rate != target_sr:
        waveform = AF.resample(waveform, sample_rate, target_sr)
    return waveform


def save_pcm16(path, waveform, sample_rate):
    path.parent.mkdir(parents=True, exist_ok=True)
    torchaudio.save(
        str(path),
        waveform.detach().cpu().float().clamp(-1.0, 1.0),
        sample_rate,
        encoding="PCM_S",
        bits_per_sample=16,
    )


def generated_index(path):
    rows = read_csv(path)
    result = {}
    for row in rows:
        prompt_id = row["prompt_id"]
        if prompt_id in result:
            raise ValueError(f"duplicate generated prompt: {prompt_id}")
        result[prompt_id] = row
    return result


def sample_id_from_path(path):
    return path.replace("/", "_").removesuffix(".flac").removesuffix(".wav")


def audio_element(path, label):
    escaped_path = html.escape(path, quote=True)
    return (
        f'<div class="audio-cell"><span>{html.escape(label)}</span>'
        f'<audio controls preload="none" src="{escaped_path}"></audio></div>'
    )


def write_index(path, rows):
    cards = []
    for row in rows:
        transcript = html.escape(row["source_transcript"].lower())
        cards.append(
            f'''<article class="sample" data-split="{row['split']}">
  <header><strong>{row['demo_id']}</strong><span>{row['split']}</span></header>
  <p>{transcript}</p>
  <div class="audio-grid">
    {audio_element(row['prompt_wav'], 'Input prompt · 3 s')}
    {audio_element(row['flowslm_continuation_wav'], 'Base Flow-SLM · 5 s')}
    {audio_element(row['tcfm_continuation_wav'], 'TCFM · 5 s')}
  </div>
</article>'''
        )

    document = f'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TCFM Oral Audio Demo</title>
<style>
:root {{ color-scheme: light; font-family: Arial, sans-serif; color: #17202a; background: #f5f7f8; }}
body {{ margin: 0; }}
main {{ width: min(1180px, calc(100% - 32px)); margin: 0 auto; padding: 28px 0 48px; }}
.top {{ display: flex; align-items: end; justify-content: space-between; gap: 16px; border-bottom: 2px solid #17202a; padding-bottom: 14px; }}
h1 {{ margin: 0; font-size: 27px; letter-spacing: 0; }}
.count {{ color: #52616b; font-size: 14px; }}
.filters {{ display: flex; gap: 8px; margin: 18px 0; }}
button {{ border: 1px solid #9aa7af; background: white; color: #17202a; padding: 7px 12px; cursor: pointer; border-radius: 4px; }}
button.active {{ border-color: #176b87; background: #176b87; color: white; }}
.sample {{ padding: 16px 0 19px; border-bottom: 1px solid #ccd4d9; }}
.sample header {{ display: flex; align-items: center; gap: 10px; }}
.sample header span {{ color: #176b87; font-size: 12px; text-transform: uppercase; }}
.sample p {{ margin: 7px 0 12px; color: #52616b; font-size: 14px; line-height: 1.45; }}
.audio-grid {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; }}
.audio-cell {{ min-width: 0; }}
.audio-cell span {{ display: block; margin-bottom: 5px; font-size: 13px; font-weight: 700; }}
audio {{ width: 100%; height: 40px; }}
@media (max-width: 760px) {{ .audio-grid {{ grid-template-columns: 1fr; }} .top {{ align-items: start; flex-direction: column; }} }}
</style>
</head>
<body>
<main>
  <div class="top"><h1>TCFM Paired Continuations</h1><div class="count">50 prompts · 3 s input · 5 s continuation</div></div>
  <nav class="filters" aria-label="Dataset split">
    <button class="active" data-filter="all">All</button>
    <button data-filter="clean">Test-clean</button>
    <button data-filter="other">Test-other</button>
  </nav>
  <section>{''.join(cards)}</section>
</main>
<script>
const buttons = document.querySelectorAll('button[data-filter]');
const samples = document.querySelectorAll('.sample');
buttons.forEach(button => button.addEventListener('click', () => {{
  buttons.forEach(item => item.classList.remove('active'));
  button.classList.add('active');
  const filter = button.dataset.filter;
  samples.forEach(sample => sample.hidden = filter !== 'all' && sample.dataset.split !== filter);
}}));
</script>
</body>
</html>
'''
    path.write_text(document)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--clean-count", type=int, default=25)
    parser.add_argument("--other-count", type=int, default=25)
    parser.add_argument("--sample-rate", type=int, default=24000)
    parser.add_argument("--prompt-sec", type=float, default=3.0)
    parser.add_argument("--continuation-sec", type=float, default=5.0)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    prompt_samples = int(round(args.prompt_sec * args.sample_rate))
    continuation_samples = int(round(args.continuation_sec * args.sample_rate))
    required_generated = prompt_samples + continuation_samples
    output_rows = []

    split_counts = {"clean": args.clean_count, "other": args.other_count}
    for split, count in split_counts.items():
        manifest_path = args.result_root / "data_audit" / "selected" / f"test_{split}_all_valid.csv"
        base_csv = args.result_root / "decoded_test" / split / "base" / "per_sample_metrics.csv"
        tcfm_csv = (
            args.result_root
            / "decoded_test"
            / split
            / f"seed_{args.seed}_tcfm"
            / "per_sample_metrics.csv"
        )
        manifest = read_csv(manifest_path)[:count]
        base = generated_index(base_csv)
        tcfm = generated_index(tcfm_csv)

        if len(manifest) != count:
            raise ValueError(f"{split}: requested {count} prompts, found {len(manifest)}")

        for source_row in manifest:
            prompt_id = sample_id_from_path(source_row["path"])
            if prompt_id not in base or prompt_id not in tcfm:
                raise ValueError(f"missing paired generation for {prompt_id}")

            ordinal = len(output_rows) + 1
            demo_id = f"{ordinal:03d}_{split}_{source_row['utt_id']}"
            sample_dir = args.output_dir / demo_id
            source = load_mono(args.audio_root / source_row["path"], args.sample_rate)
            base_full = load_mono(Path(base[prompt_id]["wav_path"]), args.sample_rate)
            tcfm_full = load_mono(Path(tcfm[prompt_id]["wav_path"]), args.sample_rate)
            if source.shape[-1] < prompt_samples:
                raise ValueError(f"source prompt shorter than requested duration: {prompt_id}")
            if base_full.shape[-1] < required_generated or tcfm_full.shape[-1] < required_generated:
                raise ValueError(f"generated waveform shorter than 8 seconds: {prompt_id}")

            prompt_path = sample_dir / "prompt_3s.wav"
            base_path = sample_dir / "flowslm_continuation_5s.wav"
            tcfm_path = sample_dir / "tcfm_continuation_5s.wav"
            save_pcm16(prompt_path, source[:, :prompt_samples], args.sample_rate)
            save_pcm16(
                base_path,
                base_full[:, prompt_samples:required_generated],
                args.sample_rate,
            )
            save_pcm16(
                tcfm_path,
                tcfm_full[:, prompt_samples:required_generated],
                args.sample_rate,
            )

            output_rows.append(
                {
                    "demo_id": demo_id,
                    "split": split,
                    "prompt_id": prompt_id,
                    "source_transcript": source_row["transcript"],
                    "prompt_wav": str(prompt_path.relative_to(args.output_dir)),
                    "flowslm_continuation_wav": str(base_path.relative_to(args.output_dir)),
                    "tcfm_continuation_wav": str(tcfm_path.relative_to(args.output_dir)),
                    "generation_seed": base[prompt_id]["seed"],
                    "base_generated_transcript": base[prompt_id]["generated_future_text"],
                    "tcfm_generated_transcript": tcfm[prompt_id]["generated_future_text"],
                    "source_audio": str(args.audio_root / source_row["path"]),
                    "base_full_audio": base[prompt_id]["wav_path"],
                    "tcfm_full_audio": tcfm[prompt_id]["wav_path"],
                }
            )

    fields = list(output_rows[0])
    with open(args.output_dir / "manifest.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output_rows)
    (args.output_dir / "manifest.json").write_text(json.dumps(output_rows, indent=2))
    write_index(args.output_dir / "index.html", output_rows)
    (args.output_dir / "README.md").write_text(
        "# TCFM oral audio demo\n\n"
        f"- Samples: {len(output_rows)} (first {args.clean_count} eligible test-clean and "
        f"first {args.other_count} eligible test-other prompts; no cherry-picking)\n"
        f"- Input: original LibriSpeech waveform, first {args.prompt_sec:g} seconds\n"
        f"- Continuations: decoded Base Flow-SLM and seed-{args.seed} TCFM outputs, "
        f"seconds {args.prompt_sec:g}-{args.prompt_sec + args.continuation_sec:g}\n"
        "- Generation protocol: free continuation, matched prompt/seed, 32 Euler ODE steps, "
        "16-stage hard Mimi RVQ\n"
        f"- Sample rate: {args.sample_rate} Hz, mono PCM16 WAV\n"
    )
    print(f"output={args.output_dir} prompts={len(output_rows)} wavs={len(output_rows) * 3}")


if __name__ == "__main__":
    main()
