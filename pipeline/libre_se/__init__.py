"""
pipeline/libre_se
===================
Modulos do projeto "libre-se" (TCC SignBridge) reaproveitados para o modo
CALIBRADO: reconhecimento por DTW contra exemplos da propria pessoa, em vez
do classificador treinado em datasets heterogeneos (que nao generalizou bem
para sinalizador/camera novos, ver pipeline/model/diagnostico_desconhecido.py).

Copiados (quase) sem alteracao de D:\\BKPPAULOAUGUSTO\\Documents\\teste_libre-se\\libre-se:
  libres_features.py, libres_v3.py, calibracao.py  -> so os imports internos
  foram ajustados para import relativo de pacote.
  detector.py -> extraido de extrair_minds_v3.py (so DetectorV3 e dependencias;
  o resto daquele arquivo e so para o pipeline de extracao do MINDS, que nao
  usamos aqui).
"""
