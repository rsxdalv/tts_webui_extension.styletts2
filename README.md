# Extension adapter for StyleTTS2

License - the source code within this repository is licensed under the MIT license.
However, when installing this package, the StyleTTS2 license takes precedence and the final license is MIT.
So, for most intents and purposes, the MIT license is the one that applies.

This extension provides a text-to-speech model that generates high-quality speech with controllable style parameters for timbre, prosody, and emotion.

## Using your own weights

By default the LibriTTS model is downloaded from Hugging Face on first use.
To use weights you already have (for example [Vokan](https://huggingface.co/ShoukanLabs/Vokan)), give each model its own folder under the TTS WebUI folder. A link to a folder or file elsewhere works too.

```
data/models/styletts2/
  vokan/
    epoch_2nd_00012.pth   one .pth file, any name
    config.yml            the config that came with it
  libritts/               optional: replaces the default download
```

* Pick the folder in the **Model** list. On the OpenAI API, set `model_name` to the folder name in a preset's parameters.
* Only use checkpoints you trust: loading a `.pth` file can run code.
* Only checkpoints that work with the LibriTTS code path load (multi-speaker StyleTTS2). Without a `config.yml`, the LibriTTS config that ships with the engine is used.
* StyleTTS2 also needs a text aligner, a pitch extractor, PL-BERT and a default reference voice. These are not part of your folder: they are downloaded once from GitHub (not Hugging Face) into `~/.cache/cached_path`. Set `CACHED_PATH_CACHE_ROOT` to keep them on another drive. To use your own copies of the first three, set `ASR_config`, `ASR_path`, `F0_path`, `PLBERT_config` and `PLBERT_path` in `config.yml` to absolute paths.
