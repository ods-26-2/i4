# 0. conferir broker
docker compose exec s6 python3 -c "from confluent_kafka.admin import AdminClient; from ods_bus.client import bootstrap_servers; print(sorted(AdminClient({'bootstrap.servers': bootstrap_servers()}).list_topics(timeout=10).topics))"

# 0. gerar léxico
docker compose run --rm s6 python3 -m s6_synthesis.lexicon.build_lexicon --features-dir dataset/features_v2 --output-dir lexicon

# T5 / 2.1 monitorar
docker compose exec s6 python3 -m ods_bus.debug tail ods.i4.sign ods.i4.facial_marker --max 30 --timeout 120

# 2.2 mock do I4 sem câmera (profile dev, não depende do p4sim)
docker compose --profile dev run --rm --no-deps i4-dev python3 -m pipeline.publica_amostra --parquet lexicon/lexicon-Aluno.parquet --confidence 0.90

# 2.4 simular o A6
docker compose exec s6 python3 -m ods_bus.debug synth ALUNO BANCO

# 3. testes offline
docker compose --profile dev run --rm --no-deps i4-dev python3 -m pipeline.model.verificar_modelo --model model_v3_e100s2.pt --features-dir dataset/features_v2

# 3.1 checar que o shmsrc enxerga o socket (com p4sim rodando e um quadro já enviado)
docker compose exec i4-dev gst-launch-1.0 shmsrc socket-path=/run/ods/p4_file_shm ! fakesink num-buffers=5


# execução, PC (WSL2 + webcam do Windows)
docker compose --profile dev up -d --build s6 p4sim i4-dev
py .\webcam_win_server.py --camera 0 --width 640 --height 480 --fps 25 --port 8765   # Windows
docker compose logs -f i4-dev        # acompanha
docker compose logs -f p4sim         # confirma "primeiro frame recebido"

# execução, Jetson (P4 real nativo, já rodando)
docker compose --profile jetson up -d --build s6 i4
docker compose logs -f i4

# ao terminar (crédito do GCP)
docker compose --profile dev --profile jetson stop

# comando docker
docker compose up -d --build 
docker compose logs -f i4.

docker system prune -a --volumes -f 
docker image prune -f

df -h 
docker system dfdocker builder prune -f



docker compose ps              # containers do projeto e status
docker compose logs -f         # logs de todos, ao vivo (Ctrl+C sai sem derrubar)
docker compose logs -f i4      # logs só do serviço i4
docker compose logs --tail 50 s6   # últimas 50 linhas do s6


docker compose stop            # para os containers, mantém eles e os volumes
docker compose down            # para e remove containers e a rede (volumes ficam)
docker compose down -v         # também apaga os volumes (cuidado: apaga `trajectories`)

docker compose up -d           # sobe em segundo plano (sem rebuild)
docker compose up -d --build   # rebuilda antes de subir (use depois de mudar código)


docker compose restart i4              # reinicia sem rebuildar
docker compose up -d --build i4        # rebuilda e recria só o i4
docker compose stop s6                 # para só o s6
docker compose start s6                # sobe de novo o que foi parado

docker compose exec i4 bash                        # shell no container em execução
docker compose exec s6 python -m ods_bus.debug tail ods.i4.sign --max 20
docker compose run --rm s6 bash                    # container novo e descartável