############################################################################
#  COLINHA GCP + DOCKER — i4 / s6 / server
#  [PC] = WSL/PowerShell no seu computador · [VM] = dentro da ods-i4
#  Todo `docker compose` na VM leva -p i4 (as imagens se chamam i4-*).
#  Atalho: export COMPOSE_PROJECT_NAME=i4
#  AO TERMINAR: stop nos containers E na VM (gasta crédito do GCP).
############################################################################


############################################################################
# 1. VM
############################################################################
# [PC] ligar / ver IP / desligar
gcloud compute instances start ods-i4 --zone=us-central1-a
gcloud compute instances list
gcloud compute instances stop  ods-i4 --zone=us-central1-a
# apagar de vez (disco também para de cobrar)
gcloud compute instances delete ods-i4 --zone=us-central1-a

# [PC] entrar na VM
gcloud compute ssh ods-i4 --zone=us-central1-a


############################################################################
# 2. LEVAR ARQUIVOS PARA A VM  (sempre rodar no [PC], nunca dentro da VM)
############################################################################
# modelos (bind mount ./models:/models na VM)
gcloud compute ssh ods-i4 --zone=us-central1-a --command="mkdir -p ~/models"
gcloud compute scp --zone=us-central1-a model_v4_e60s1_aug.pt expression_model_v1.pt ods-i4:~/models/
# se der Permission denied (pasta criada pelo Docker como root), na VM:
#   sudo chown -R $USER:$USER ~/models

# imagens prontas (sem rebuild)
docker save i4-server i4-i4 i4-s6 | gzip > i4-images.tar.gz
gcloud compute scp --zone=us-central1-a i4-images.tar.gz docker-compose.yml ods-i4:~/
# [VM]
docker load < i4-images.tar.gz
rm i4-images.tar.gz        # libera disco


############################################################################
# 3. SUBIR / DERRUBAR  [VM]
############################################################################
docker compose -p i4 up -d --no-build       # sobe (NUNCA --build na VM: não há Dockerfile)
docker compose -p i4 ps                     # status
docker compose -p i4 stop                   # para (use ao fim de cada teste)
docker compose -p i4 down                   # remove containers e rede
docker compose -p i4 down -v                # + apaga volume trajectories

# um serviço só
docker compose -p i4 stop i4
docker compose -p i4 restart i4
docker compose -p i4 up -d --no-build --force-recreate i4   # recria (mount/env novo)


############################################################################
# 4. LOGS  [VM]
############################################################################
docker logs -f i4-i4-1                      # sinais reconhecidos
docker logs -f i4-server-1                  # "Conexão de vídeo aberta", "Pessoa com rosto detectada"
docker logs -f i4-s6-1                      # síntese
docker logs --since 2m i4-i4-1              # só o recente (evita confundir com erro antigo)
docker compose -p i4 logs -f                # todos


############################################################################
# 5. TESTE COM VÍDEO REAL
############################################################################
# [PC] T1: túnel SSH (deixe aberto; a 18080 não fica exposta na internet)
gcloud compute ssh ods-i4 --zone=us-central1-a -- -N -L 18080:localhost:18080
# [PC] T2: webcam (Windows)
py .\webcam.py --url ws://localhost:18080/ws/video --preview --fps 15 --quality 70
# [VM] T3/T4: logs do server e do i4 (seção 4)
# Faça o sinal, abaixe a mão e espere ~1 s (--gap) para o sinal fechar.
# Só um cliente de vídeo por vez no server.


############################################################################
# 6. TESTES SEM CÂMERA  [VM]
############################################################################
# monitorar o Kafka (termina sozinho)
docker compose -p i4 exec s6 python3 -m ods_bus.debug tail ods.i4.sign ods.i4.facial_marker --max 20 --timeout 120

# broker responde? lista tópicos
docker compose -p i4 exec s6 python3 -c "from confluent_kafka.admin import AdminClient; from ods_bus.client import bootstrap_servers; print(sorted(AdminClient({'bootstrap.servers': bootstrap_servers()}).list_topics(timeout=10).topics))"

# simular o A6 pedindo síntese ao S6
docker compose -p i4 exec s6 python3 -m ods_bus.debug synth ALUNO BANCO --lexicon-version lexicon-a6-1.3
docker compose -p i4 exec s6 python3 -m ods_bus.debug synth ALUNO BANCO CINCO --speed 1.5 --marker INTERROGATIVA_SN

# mock do I4 sem câmera
docker compose -p i4 run --rm i4 python3 -m pipeline.publica_amostra --parquet lexicon/lexicon-Aluno.parquet --confidence 0.90


############################################################################
# 7. DIAGNÓSTICO RÁPIDO  [VM]
############################################################################
docker ps -a                                          # estado real (Restarting = loop de crash)
docker images                                         # i4-server, i4-i4, i4-s6 presentes?
docker compose -p i4 exec i4 ls -lh /models           # container enxerga os .pt?
docker inspect i4-i4-1 --format '{{json .Mounts}}'    # de onde o volume é montado
docker compose -p i4 exec i4 env | grep ODS           # broker em uso
df -h /                                               # espaço em disco da VM
docker system prune -a                                # limpa imagens/containers não usados (pede confirmação)

# Problemas já vistos:
#  "No such image hugo-*"        -> faltou -p i4
#  "open dockerfile.*"           -> usou --build; use --no-build
#  FileNotFoundError /models/... -> .pt fora de ~/models ou mount velho: --force-recreate
#  bootstrap vazio               -> ${ODS_KAFKA_BOOTSTRAP:-34.66.235.91:9093} no compose
#  libEGL.so.1                   -> libegl1/libgles2 no Dockerfile do i4