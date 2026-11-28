# Hugging Face Space (Docker SDK, free CPU). Built from the folder made by scripts/build_space.sh.
FROM python:3.12-slim

# Spaces run the container as user 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface
WORKDIR /home/user/app

# CPU-only torch and torchvision (same index, so they match): the CUDA build is several GB larger and the Space has no GPU
COPY --chown=user requirements-app.txt .
RUN pip install --no-cache-dir --user torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir --user -r requirements-app.txt

# Bake the CLIP weights into the image, so the app doesn't download them on every start
RUN python -c "import open_clip; open_clip.create_model_and_transforms('ViT-B-32', pretrained='laion2b_s34b_b79k')"

COPY --chown=user app/ app/
COPY --chown=user models/ models/
COPY --chown=user evals/ evals/

EXPOSE 8501
# XSRF protection off: inside the Spaces iframe it blocks file uploads (403)
CMD ["streamlit", "run", "app/app.py", "--server.port=8501", "--server.address=0.0.0.0", \
     "--server.enableXsrfProtection=false", "--browser.gatherUsageStats=false"]
