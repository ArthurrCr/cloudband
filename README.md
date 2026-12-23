# cloudband

Segmentação de nuvem e sombra no CloudSEN12+: comparação controlada entre arquiteturas (OCM, Swin-T + UPerNet, DINOv3),
perdas e conjuntos de bandas. O que já foi testado está em [`docs/experimentos.md`](docs/experimentos.md).

Os artigos lidos, com ficha de leitura, estão em [`docs/literatura/`](docs/literatura/README.md).

## Notebooks no molab

| Notebook | Para quê | Abrir |
|---|---|---|
| `notebooks/05_l1c13_training/train_l1c13_molab.py` | Treina um experimento, escolhido no seletor "Experiment": `l1c13-ft` (13 bandas, Focal Tversky), `rgb` (RGB com DINOv3) ou `l1c13` | [![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/ArthurrCr/cloudband/blob/main/notebooks/05_l1c13_training/train_l1c13_molab.py) |
| `notebooks/05_l1c13_training/evaluate_l1c13_molab.py` | Avalia as 13 bandas no teste L1C (com Focal Tversky quando as 5 seeds terminarem) | [![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/ArthurrCr/cloudband/blob/main/notebooks/05_l1c13_training/evaluate_l1c13_molab.py) |
| `notebooks/05_l1c13_training/operating_point_l1c13_molab.py` | Ponto de operação em sombra: varre um viés nos modelos já treinados, com as duas perdas (só inferência) | [![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/ArthurrCr/cloudband/blob/main/notebooks/05_l1c13_training/operating_point_l1c13_molab.py) |

O notebook de treino clona a `main` ao abrir. Para o `rgb`, o token do Hugging Face precisa ser de uma conta que aceitou
a licença do DINOv3 em [timm/vit_large_patch16_dinov3.sat493m](https://huggingface.co/timm/vit_large_patch16_dinov3.sat493m);
o notebook confere o acesso antes de treinar.
