# Dados auxiliares — PIV Parte III (Oeiras)

Extrair este ZIP na raiz do repositório tesla6cameras3Dreconstruction. Colocar os dois ZIP de vídeos originais em data/raw/ sem recodificar (SEI preservado).

- data/calibration/tesla_calibration_6_cameras.zip: calibração intrínseca existente das seis câmaras; rear corresponde a back.
- data/calibration/extrinsics_provisional_v1.json: extrínsecos provisórios relativamente à câmara frontal, não ao eixo traseiro nem a ground truth.
- data/telemetry/: CSV originais disponíveis de front e right_pillar do primeiro clip. Para restantes câmaras/clip extrair SEI dos MP4.
- data/pointclouds/v1/: nuvens esparsas RGB, versão experimental 17–22 s, e dados MAT correspondentes. Não confundir o referencial da V1 com a V3.
- data/pointclouds/v3/: poses e intrínsecos de processamento V3 (36 instantes, seis câmaras, 16–30 s), documentação original e métricas. A malha GLB está no ZIP V3 separado.
- docs/CONTEXTO_PIV_PARTE_III.md: contexto anterior do trabalho, incluindo a componente geométrica.

Todas as poses e extrínsecos são provisórios. A V3 usa Bundle Adjustment, SGM, TSDF e regularização planar; não é validação independente nem produto final da Pessoa 1. Inspecionar código e convenções originais antes de converter para T_world_ego.
