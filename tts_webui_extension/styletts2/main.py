import contextlib
import functools
import os

import gradio as gr
from gradio_iconbutton import IconButton

from tts_webui.decorators.gradio_dict_decorator import dictionarize
from tts_webui.utils.randomize_seed import randomize_seed_ui
from tts_webui.utils.manage_model_state import manage_model_state
from tts_webui.utils.list_dir_models import unload_model_button
from tts_webui.utils.OpenFolderButton import OpenFolderButton
from tts_webui.utils.get_path_from_root import get_path_from_root
from tts_webui.decorators.decorator_apply_torch_seed import decorator_apply_torch_seed
from tts_webui.decorators.decorator_log_generation import decorator_log_generation
from tts_webui.decorators.decorator_save_metadata import decorator_save_metadata
from tts_webui.decorators.decorator_save_wav import decorator_save_wav
from tts_webui.decorators.decorator_add_base_filename import decorator_add_base_filename
from tts_webui.decorators.decorator_add_date import decorator_add_date
from tts_webui.decorators.decorator_add_model_type import decorator_add_model_type
from tts_webui.decorators.log_function_time import log_function_time
from tts_webui.extensions_loader.decorator_extensions import (
    decorator_extension_outer,
    decorator_extension_inner,
)

SAMPLE_RATE = 24_000

# The user's own weights: one folder per model, with one .pth checkpoint and its config.yml
MODELS_DIR = get_path_from_root("data", "models", "styletts2")
# A folder of this name replaces the default model's download
DEFAULT_MODEL = "libritts"


def list_models():
    os.makedirs(MODELS_DIR, exist_ok=True)
    return [("LibriTTS (default)", "")] + [
        (name, name)
        for name in sorted(os.listdir(MODELS_DIR))
        if name != DEFAULT_MODEL and os.path.isdir(os.path.join(MODELS_DIR, name))
    ]


def find_local_model(model_name):
    """(checkpoint, config) of a folder in data/models/styletts2, or (None, None) to
    download the default model."""
    name = model_name or DEFAULT_MODEL
    if name != os.path.basename(name) or name in (".", ".."):
        raise ValueError(f"model_name is the name of a folder in {MODELS_DIR}")
    folder = os.path.join(MODELS_DIR, name)
    # lexists: a broken link (say, an unplugged drive) is an error, not a reason to download
    if not model_name and not os.path.lexists(folder):
        return None, None
    checkpoints = (
        [
            f
            for f in os.listdir(folder)
            if f.endswith(".pth") and os.path.isfile(os.path.join(folder, f))
        ]
        if os.path.isdir(folder)
        else []
    )
    if len(checkpoints) != 1:
        raise FileNotFoundError(
            f"{folder} needs exactly one .pth checkpoint, found {len(checkpoints)}"
        )
    config = os.path.join(folder, "config.yml")
    if not os.path.isfile(config):
        import styletts2

        # the LibriTTS config that comes with the package
        config = os.path.join(
            os.path.dirname(styletts2.__file__), "Configs", "config_libritts.yml"
        )
    return os.path.join(folder, checkpoints[0]), config


def download_punkt():
    # ensure that nltk punkt_tab is downloaded
    import nltk

    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        print("Downloading NLTK punkt resource...")
        nltk.download("punkt_tab")


@contextlib.contextmanager
def full_torch_load():
    """StyleTTS2's checkpoints pickle more than tensors, which torch 2.6 and later refuse
    by default. Lift that only while the model loads."""
    key = "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"
    previous = os.environ.get(key)
    os.environ[key] = "1"
    try:
        yield
    finally:
        if previous is None:
            del os.environ[key]
        else:
            os.environ[key] = previous


@manage_model_state("style_tts2")
def get_model(model_name=""):
    checkpoint, config = find_local_model(model_name)

    from styletts2.tts import StyleTTS2

    download_punkt()

    if checkpoint:
        print(f"Loading StyleTTS2 from {checkpoint} with {config}")

    with full_torch_load():
        return StyleTTS2(model_checkpoint_path=checkpoint, config_path=config)


def preview_phonemization(text):
    from nltk.tokenize import word_tokenize
    from styletts2.phoneme import PhonemeConverterFactory

    # the phonemizer needs no model weights, so none are loaded (or downloaded)
    download_punkt()
    phoneme_converter = PhonemeConverterFactory.load_phoneme_converter("gruut")
    text = text.strip()
    text = text.replace('"', "")
    phonemized_text = phoneme_converter.phonemize(text)
    ps = word_tokenize(phonemized_text)
    phoneme_string = " ".join(ps)
    return phoneme_string


def tts(
    text,
    alpha=0.3,
    beta=0.7,
    diffusion_steps=5,
    embedding_scale=1,
    model_name="",
    **kwargs,
):
    model = get_model(model_name or "")
    audio_array = model.inference(
        text=text,
        alpha=alpha,
        beta=beta,
        diffusion_steps=diffusion_steps,
        embedding_scale=embedding_scale,
        # target_voice_path=target_voice_path,
        # ref_s=None,
        # phonemize=True
    )
    return {"audio_out": (SAMPLE_RATE, audio_array)}


@functools.wraps(tts)
@decorator_extension_outer
@decorator_apply_torch_seed
@decorator_save_metadata
@decorator_save_wav
@decorator_add_model_type("style_tts2")
@decorator_add_base_filename
@decorator_add_date
@decorator_log_generation
@decorator_extension_inner
@log_function_time
def generate_audio_styleTTS2(
    *args,
    **kwargs,
):
    return tts(*args, **kwargs)


def ui():
    gr.Markdown(
        """
        # StyleTTS2
        It uses the [StyleTTS2](https://styletts2.github.io/) model via the [Python Package](https://github.com/sidharthrajaram/StyleTTS2).
        As a result, the phonemizer is a MIT licensed subsitute.

        Parameters:
        * model: LibriTTS (default), or your own weights: put each in its own folder under
          `data/models/styletts2` (one `.pth` and its `config.yml`; links work). A folder
          named `libritts` replaces the default download.
        * text: Input text to turn into speech.
        * alpha: Determines timbre of speech, higher means style is more suitable to text than to the target voice.
        * beta: Determines prosody of speech, higher means style is more suitable to text than to the target voice.
        * diffusion_steps: The more the steps, the more diverse the samples are, with the cost of speed.
        * embedding_scale: Higher scale means style is more conditional to the input text and hence more emotional.
        """
    )
    with gr.Tabs():
        with gr.Tab("Default Voice"):
            with gr.Row():
                main_ui_tab()
        with gr.Tab("Voice Cloning"):
            gr.Markdown("Not implemented yet.")
        with gr.Tab("Multi-Voice"):
            gr.Markdown("Not implemented yet.")
        with gr.Tab("LJSpeech"):
            gr.Markdown("Not implemented yet.")


def main_ui_tab():
    with gr.Column():
        with gr.Row():
            model_name = gr.Dropdown(label="Model", choices=list_models(), value="")
            IconButton("refresh").click(
                fn=lambda: gr.Dropdown(choices=list_models()),
                outputs=[model_name],
                api_name="style_tts2_get_models",
            )
            OpenFolderButton(MODELS_DIR, api_name="style_tts2_open_model_dir")

        text = gr.Textbox(label="Text", lines=3, placeholder="Enter text here...")

        generate_button = gr.Button("Generate", variant="primary")
        preview_phonemized_text_button = gr.Button("Preview phonemized text")
        phonemized_text = gr.Textbox(
            label="Phonemized text (what the model will see)", interactive=False
        )

        preview_phonemized_text_button.click(
            fn=preview_phonemization,
            inputs=[text],
            outputs=[phonemized_text],
            api_name="style_tts2_phonemize",
        )

        # with gr.Column():
        alpha = gr.Slider(
            label="Alpha (timbre)", minimum=-0.5, maximum=2.0, value=0.3
        )
        beta = gr.Slider(
            label="Beta (prosody)", minimum=-1.0, maximum=2.0, value=0.7
        )
        diffusion_steps = gr.Slider(
            label="Diffusion Steps (diversity)",
            minimum=1,
            maximum=20,
            value=5,
            step=1,
        )
        embedding_scale = gr.Slider(
            label="Embedding Scale (emotion)", minimum=0.5, maximum=1.5, value=1.0
        )
        reset_params_button = gr.Button("Reset params")
        unload_model_button("style_tts2")
        reset_params_button.click(
            fn=lambda: [
                gr.Slider(value=0.3),
                gr.Slider(value=0.7),
                gr.Slider(value=5),
                gr.Slider(value=1.0),
            ],
            outputs=[
                alpha,
                beta,
                diffusion_steps,
                embedding_scale,
            ],
        )

    with gr.Column():
        audio_out = gr.Audio(label="Generated audio")

        seed, randomize_seed_callback = randomize_seed_ui()

        input_dict = {
            model_name: "model_name",
            text: "text",
            alpha: "alpha",
            beta: "beta",
            diffusion_steps: "diffusion_steps",
            embedding_scale: "embedding_scale",
            seed: "seed",
        }

        output_dict = {
            "audio_out": audio_out,
            "metadata": gr.JSON(label="Metadata", visible=False),
            "folder_root": gr.Textbox(label="Folder root", visible=False),
        }

    generate_button.click(
        **randomize_seed_callback,
    ).then(
        **dictionarize(
            fn=generate_audio_styleTTS2,
            inputs=input_dict,
            outputs=output_dict,
        ),
        api_name="style_tts2_generate",
    )


def extension__tts_generation_webui():
    ui()
    from .openai_api_adapter import register

    register()

    return {
        "package_name": "extension_styletts2",
        "name": "StyleTTS2",
        "requirements": "git+https://github.com/rsxdalv/extension_styletts2@main",
        "description": "StyleTTS2 is a text-to-speech model that generates high-quality speech with controllable style",
        "extension_type": "interface",
        "extension_class": "text-to-speech",
        "author": "StyleTTS2 Team",
        "extension_author": "rsxdalv",
        "license": "MIT",
        "website": "https://styletts2.github.io/",
        "extension_website": "https://github.com/rsxdalv/extension_styletts2",
        "extension_platform_version": "0.0.1",
    }


if __name__ == "__main__":
    if "demo" in locals():
        locals()["demo"].close()
    with gr.Blocks() as demo:
        ui()
    demo.launch()
    # python -m workspace.extension_styletts2.extension_styletts2.main
