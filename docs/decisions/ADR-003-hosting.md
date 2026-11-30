# ADR-003: Host on a Gradio Space with ZeroGPU, keep Streamlit for local use

- **Date:** 2026-11-30
- **Status:** accepted
- **Context:**
  - The plan was a Docker Space running the Streamlit app on free CPU hardware (P4-09). The Docker image was built and tested locally.
  - Hugging Face's docs now say: "Gradio and Docker Spaces run on compute and require a paid plan to create: PRO for personal accounts, Team or Enterprise for organizations. Free personal accounts in good standing can still host up to 2 Gradio Spaces running on ZeroGPU." ([Spaces overview](https://huggingface.co/docs/hub/spaces-overview))
  - The project's cost target is €0.
- **Options considered:**
  - **A. Docker Space with Streamlit.** Pros: the app is already built and the image tested. Cons: needs PRO ($9/month), so it breaks the €0 target.
  - **B. Gradio Space on ZeroGPU.** Pros:
    - free for personal accounts in good standing (verified email, account older than 30 days), up to 2 Spaces;
    - visitors get a daily GPU quota for free.

    Cons:
    - needs a second UI (Gradio);
    - torch must be on the ZeroGPU list, so the Space uses 2.13 instead of 2.15;
    - ZeroGPU must be selected by hand in the Space settings, because there is no README key for it;
    - each call waits for a GPU, and visitors use up a daily quota (5 min/day for free accounts, 2 min unauthenticated);
    - a GPU is overkill for a model that tags an image in 0.05 s on CPU.
  - **C. Streamlit Community Cloud.** Pros: free, and the Streamlit app runs as is (as in P3). Cons: 1 GB memory limit, tight for torch + CLIP; the brief asked for a Hugging Face Space.
- **Decision:** B.
  - `app_gradio.py` has the same behaviour as the Streamlit app.
  - Both apps share `app/tagger.py` (prediction) and `app/report.py` (labels, summary, About text), so they can't drift apart.
  - `scripts/build_space.sh` builds the Space folder with `app.py`, the Gradio README metadata and `requirements.txt`.
  - Inference is wrapped in `@spaces.GPU(duration=15)`, and the CLIP model is put on `cuda` at module level, as the ZeroGPU docs ask.
  - Outside ZeroGPU (locally, or without the `spaces` package) the decorator does nothing and the model runs on CPU or Apple MPS.
  - The Streamlit app (`app/app.py`) stays for local use. The Dockerfile is removed.
- **Consequences:**
  - Easier: €0 hosting.
  - Harder:
    - two UIs to keep in sync; only the layout code differs;
    - the Space depends on ZeroGPU availability and visitor quotas;
    - the first call after idle waits for a GPU, so the < 2 s target holds for the model but not always for a cold Space.
  - The ZeroGPU docs list torch 2.8–2.13; we pin 2.13.0 and torchvision 0.28.0. The classifiers were trained on embeddings from torch 2.15. The Space versions were tested locally and give the same tags on the examples.
  - If ZeroGPU stops being free, option C is the fallback.
