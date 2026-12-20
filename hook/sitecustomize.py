import os

if any(os.environ.get(k) for k in ("AFT_RECORD", "AFT_REFINE", "AFT_LORA", "AFT_STEPS", "AFT_TIMES")):
    try:
        import aft

        aft.install()
    except ImportError:  # a process without MLX (e.g. a PyTorch worker) runs unpatched
        pass

if os.environ.get("AFT_REUSE_PCM") == "1":
    import overlap

    overlap.install()
