# whisper-large-v3-arabic-dialectal-v2-ct2 (`int8_float16`)

CTranslate2 (`int8_float16`, `ctranslate2==4.8.2`) build of [`oddadmix/whisper-large-v3-arabic-dialectal-v2`](https://huggingface.co/oddadmix/whisper-large-v3-arabic-dialectal-v2) (Apache-2.0, fine-tuned from `openai/whisper-large-v3` on 13 Arabic dialects including Gulf/Saudi, Bahraini, Yemeni, Iraqi, Egyptian, and Levantine) ready for **`faster-whisper==1.2.1`** and **[AutoClip](https://github.com/zhouxiaoka/autoclip)**.

## Included CTranslate2 Files
- `model.bin` (`1,551,326,177` bytes — `int8_float16`, split & gzip-compressed in `parts/` for fast parallel download without Git LFS limits)
- `config.json` (with all 10 `alignment_heads` for word-level karaoke timestamps, `lang_ids`, `suppress_ids`, `suppress_ids_begin`)
- `tokenizer.json`
- `vocabulary.json`
- `preprocessor_config.json` (extracted from Transformers v5 `processor_config.json` with `feature_size: 128`)

## One-Command Install into AutoClip (Windows / macOS / Linux)

Requires only Python 3.10+ (no external packages — uses Python standard library only, downloads in 4 parallel streams with resume & SHA256 verification, and installs directly into AutoClip's `whisper-models/hub` cache):

```powershell
curl.exe -fsSL https://raw.githubusercontent.com/mlcraze5/whisper-large-v3-arabic-dialectal-v2-ct2/v1.0.0/install_to_autoclip.py -o install_to_autoclip.py
python install_to_autoclip.py
```

Or download the entire repository archive from [Releases (`v1.0.0`)](https://github.com/mlcraze5/whisper-large-v3-arabic-dialectal-v2-ct2/releases/tag/v1.0.0), extract it, and run:

```powershell
python install_to_autoclip.py
```

Default Windows target snapshot path:
```text
%APPDATA%\AutoClip\whisper-models\hub\models--oddadmix--whisper-large-v3-arabic-dialectal-v2-ct2\snapshots\main\
```
(with `refs\main` automatically written).

## `asr_catalog.json` Entry for AutoClip

Add this entry to `local_models` in AutoClip's `backend/presets/asr_catalog.json`:

```json
{
  "engine": "faster-whisper",
  "model_id": "ar-dialectal-v2",
  "repo_id": "oddadmix/whisper-large-v3-arabic-dialectal-v2-ct2",
  "mirrors": {
    "huggingface": "oddadmix/whisper-large-v3-arabic-dialectal-v2-ct2",
    "hf-mirror": "oddadmix/whisper-large-v3-arabic-dialectal-v2-ct2",
    "modelscope": "oddadmix/whisper-large-v3-arabic-dialectal-v2-ct2"
  },
  "size": "~1.55 GB",
  "size_bytes": 1556328423,
  "min_ram_gb": 8,
  "languages": [
    "ar",
    "multilingual"
  ],
  "supports_word_timestamps": true,
  "tier": "flagship",
  "accuracy": "Arabic Dialects (Gulf/Colloquial)",
  "speed": "Fast (int8_float16)",
  "description": "Whisper large-v3 fine-tuned on 13 Arabic dialects (Gulf, Egyptian, Levantine, Iraqi)"
}
```

## License & Attribution
- Licensed under **Apache-2.0**.
- Fine-tuned weights: [`oddadmix/whisper-large-v3-arabic-dialectal-v2`](https://huggingface.co/oddadmix/whisper-large-v3-arabic-dialectal-v2)
- Base model: [`openai/whisper-large-v3`](https://huggingface.co/openai/whisper-large-v3)
