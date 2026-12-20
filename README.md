# Oeiras Reality View · PIV Parte III

Com as gravações das seis câmaras de um Tesla, reconstruímos um percurso de **209,61 m em Oeiras**. O visualizador combina fachadas em 3D Gaussian Splatting, um piso com textura fotográfica e o movimento estimado dos veículos.

![O Tesla Model Y branco aproxima-se de uma passadeira na reconstrução 3D de Oeiras](docs/oeiras.gif)

## Abrir a demonstração

Precisas de Python 3.10 ou superior, de um navegador com WebGL 2 e do pacote privado `PIV_PART3_DEMO_FINAL.zip`. A demonstração funciona sem instalar dependências Python.

1. Abre o ZIP e entra em `PART3/CODE/`. Copia as pastas `demo/` e `inputs/` para `Projeto/Parte3/`, ao lado de `main.py`.
2. Na raiz do repositório, executa os dois comandos abaixo.

   ```bash
   cd Projeto/Parte3
   python3 main.py demo
   ```

3. Abre [o visualizador](http://127.0.0.1:8938/) e carrega em **▶**. Usa **Chase** para seguir o Tesla, **Orbit** para explorar a rua e **H** para ocultar os controlos.

[Reprodução e testes](docs/REPRODUCTION.md) · [Versão anterior](docs/DEVELOPMENT.md) · [Créditos e licenças](viewer/CREDITS.md)
