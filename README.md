# cloudband

Segmentação de nuvem e sombra no CloudSEN12+: comparação controlada entre arquiteturas (OCM, Swin-T + UPerNet, DINOv3),
perdas e conjuntos de bandas. O que já foi testado está em [`docs/experimentos.md`](docs/experimentos.md).

Os artigos lidos, com ficha de leitura, estão em [`docs/literatura/`](docs/literatura/README.md).

## Notebooks no molab

| Notebook | Para quê | Abrir |
|---|---|---|
| `notebooks/05_l1c13_training/train_l1c13_molab.py` | Treina um experimento, escolhido no seletor "Experiment": `rgb` (RGB com os dois DINOv3), `l1c13-ft` (13 bandas, Focal Tversky) ou `l1c13` | [![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/ArthurrCr/cloudband/blob/main/notebooks/05_l1c13_training/train_l1c13_molab.py) |
| `notebooks/05_l1c13_training/evaluate_l1c13_molab.py` | Avalia as 13 bandas no teste L1C (com Focal Tversky quando as 5 seeds terminarem) | [![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/ArthurrCr/cloudband/blob/main/notebooks/05_l1c13_training/evaluate_l1c13_molab.py) |
| `notebooks/05_l1c13_training/operating_point_l1c13_molab.py` | Ponto de operação em sombra: varre um viés nos modelos já treinados, com as duas perdas (só inferência) | [![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/ArthurrCr/cloudband/blob/main/notebooks/05_l1c13_training/operating_point_l1c13_molab.py) |
| `notebooks/05_l1c13_training/kappaset_l1c13_molab.py` | Validação externa no KappaSet dos 30 modelos de 13 bandas (só inferência; lê do Zenodo aos poucos e retoma de onde parou) | [![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/ArthurrCr/cloudband/blob/main/notebooks/05_l1c13_training/kappaset_l1c13_molab.py) |
| `notebooks/05_l1c13_training/boa_price_molab.py` | Preço do BOA (só inferência): OmniCloudMask 1.0 a 4.0 com viés em sombra, controle em nuvem, viés previsto pela raridade e KappaSet sem os quadrados repetidos. Rodar depois dos dois de cima | [![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/ArthurrCr/cloudband/blob/main/notebooks/05_l1c13_training/boa_price_molab.py) |
| `notebooks/05_l1c13_training/double_epochs_molab.py` | Últimas checagens do artigo 1: sobreposição do nosso teste com os dados do OmniCloudMask 3.0 e 4.0 (sem GPU) e seis treinos com o dobro de épocas, com as conclusões relidas. Rodar depois do de cima | [![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/ArthurrCr/cloudband/blob/main/notebooks/05_l1c13_training/double_epochs_molab.py) |
| `notebooks/05_l1c13_training/scenes_molab.py` | Figura do artigo 1 com três cenas reais, escolhidas por regra: imagem, rótulo e máscara sem e com a constante (só inferência em três imagens, não precisa de GPU). Rodar depois de `operating_point` e `boa_price` | [![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/ArthurrCr/cloudband/blob/main/notebooks/05_l1c13_training/scenes_molab.py) |
| `notebooks/05_l1c13_training/label_edges_molab.py` | Teste das bordas do artigo 1: as notas de sombra e da máscara sem os pixels junto das bordas do rótulo (só inferência, com GPU; retoma de onde parou). Rodar depois de `operating_point` e `boa_price` | [![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/ArthurrCr/cloudband/blob/main/notebooks/05_l1c13_training/label_edges_molab.py) |
| `notebooks/05_l1c13_training/dilation_molab.py` | A constante na nota de sombra contra a dilatação da máscara, no artigo 1: o que cada uma deixa passar com o mesmo céu limpo perdido (só inferência, com GPU; retoma de onde parou). Rodar depois de `operating_point` e `boa_price` | [![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/ArthurrCr/cloudband/blob/main/notebooks/05_l1c13_training/dilation_molab.py) |
| `notebooks/05_l1c13_training/composite_molab.py` | Teste de uso do artigo 1: a imagem sem nuvem que cada máscara dá, com as 5 datas de cada região do teste, contra a feita com a máscara do anotador (só inferência, com GPU; retoma de onde parou). Rodar depois de `operating_point` e `boa_price` | [![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/ArthurrCr/cloudband/blob/main/notebooks/05_l1c13_training/composite_molab.py) |
| `notebooks/05_l1c13_training/joint_molab.py` | Última comparação do artigo 1: a constante em toda a máscara contra a constante só na sombra e a dilatação, no CloudSEN12+ e no KappaSet (só inferência, com GPU; retoma de onde parou). Rodar depois de `dilation` | [![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/ArthurrCr/cloudband/blob/main/notebooks/05_l1c13_training/joint_molab.py) |

O notebook de treino clona a `main` ao abrir. Para o `rgb`, o token do Hugging Face precisa ser de uma conta que aceitou
a licença nas páginas dos dois modelos: [ViT-L satélite](https://huggingface.co/timm/vit_large_patch16_dinov3.sat493m) e
[ConvNeXt-L web](https://huggingface.co/timm/convnext_large.dinov3_lvd1689m). O notebook confere o acesso antes de treinar.
