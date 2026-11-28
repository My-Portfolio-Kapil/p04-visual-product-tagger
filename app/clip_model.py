"""CLIP ViT-B-32 (open_clip, LAION-2B weights): image and text embeddings."""
import torch
import open_clip

MODEL_NAME = "ViT-B-32"
PRETRAINED = "laion2b_s34b_b79k"


def device():
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load(dev=None):
    dev = dev or device()
    model, _, preprocess = open_clip.create_model_and_transforms(MODEL_NAME, pretrained=PRETRAINED)
    model.eval().to(dev)
    return model, preprocess, open_clip.get_tokenizer(MODEL_NAME), dev


@torch.no_grad()
def embed_images(model, preprocess, images, dev):
    """PIL images -> L2-normalised embeddings (n, 512) as numpy."""
    x = torch.stack([preprocess(im.convert("RGB")) for im in images]).to(dev)
    e = model.encode_image(x)
    return (e / e.norm(dim=-1, keepdim=True)).float().cpu().numpy()


@torch.no_grad()
def embed_texts(model, tokenizer, texts, dev):
    e = model.encode_text(tokenizer(texts).to(dev))
    return (e / e.norm(dim=-1, keepdim=True)).float().cpu().numpy()
