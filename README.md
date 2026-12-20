# Oeiras Reality View · PIV Parte III

Reconstruímos um percurso de **209,61 m em Oeiras** a partir das gravações de seis câmaras de um Tesla. O visualizador combina 3D Gaussian Splatting, um piso com textura fotográfica e o movimento estimado dos veículos.

![O Tesla Model Y branco aproxima-se de uma passadeira na reconstrução 3D de Oeiras](viewer/oeiras.gif)

## Abrir a demonstração

Precisas de Python 3.10 ou superior, de um navegador com WebGL 2 e do pacote privado `PIV_PART3_DEMO_FINAL.zip`.

1. Abre a pasta que contém `main.py`. No MEEC-PIV é `Projeto/Parte3/`. No portefólio é a raiz do repositório.
2. Do ZIP, copia as pastas `PART3/CODE/demo/` e `PART3/CODE/inputs/` para junto de `main.py`.
3. Nessa pasta, executa o comando abaixo.

```bash
python3 main.py demo
```

Abre [o visualizador](http://127.0.0.1:8938/) e carrega em **▶**. Usa **Chase** para seguir o Tesla, **Orbit** para explorar a rua e **H** para ocultar os controlos.

<details>
<summary>Verificar a reconstrução e o movimento</summary>

A demonstração usa apenas a biblioteca padrão do Python. Para reproduzir as quatro exportações em CPU e verificar o movimento, usa um ambiente Python 3.10 com as dependências indicadas.

```bash
python3 -m pip install -r requirements.txt
python3 main.py run
python3 main.py motion verify
```

Os ficheiros gerados ficam em `results/rebuilt/`. Os dados privados e os modelos ficam fora do Git.

</details>

[Créditos e licenças](viewer/CREDITS.md)
