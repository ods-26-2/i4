# I4 — Execução com Docker

Este documento descreve como construir, executar, testar e monitorar o serviço I4 utilizando Docker Compose.

Existem dois modos de execução:

- **Dev (PC):** utiliza o P4 simulado (`p4sim`), que recebe imagens da webcam do Windows via HTTP e disponibiliza os frames por SHM para o I4.
- **Jetson (Real):** utiliza o P4 executando nativamente no Jetson, com a câmera IMX519. O container I4 acessa o socket SHM disponibilizado pelo P4.

## 1. Pré-requisitos

### Ambiente de desenvolvimento (PC)

- Docker e Docker Compose instalados no WSL2.
- Webcam disponível no Windows.
- Python instalado no Windows.
- Arquivos do projeto disponíveis no WSL2.
- Arquivo `docker-compose.yml` configurado.

### Ambiente real (Jetson)

- Docker e Docker Compose instalados.
- P4 executando nativamente no host.
- Câmera IMX519 configurada e funcionando.
- Socket SHM do P4 disponível para o container.
- Arquivos de modelos disponíveis no diretório `models/`.

## 2. Configuração do Kafka

O endereço do broker Kafka é configurado pela variável de ambiente `ODS_KAFKA_BOOTSTRAP`.

Crie um arquivo `.env` na mesma pasta do `docker-compose.yml`:

```env
ODS_KAFKA_BOOTSTRAP=34.66.235.91:9093
```

O endereço acima corresponde ao broker de testes na nuvem. Para utilizar outro broker, basta alterar o valor no `.env`.

O Docker Compose disponibiliza essa variável dentro dos containers através de `environment`.

O código Python recupera o endereço utilizando:

```python
os.environ.get("ODS_KAFKA_BOOTSTRAP", DEFAULT_BOOTSTRAP)
```

Se a variável não estiver definida, será utilizado o endereço padrão configurado no código.

**Importante:** o arquivo `.env` é carregado automaticamente pelo Docker Compose. Não é necessário executar `export` quando ele está configurado corretamente.

## 3. Construção das imagens

Na primeira execução, ou após alterações nas dependências ou no Dockerfile:

```bash
docker compose build
```

Também é possível construir e iniciar os serviços diretamente:

```bash
docker compose up -d --build
```

Para construir somente um serviço:

```bash
docker compose build i4-dev
docker compose build i4
```

## 4. Execução no PC (desenvolvimento)

Neste modo, o P4 é simulado. A webcam do Windows envia os frames para o serviço `p4sim`, que disponibiliza os dados em SHM para o container `i4-dev`.

### 4.1. Iniciar os containers

No terminal WSL2, dentro da pasta do projeto:

```bash
docker compose --profile dev up -d --build p4sim i4-dev
```

São iniciados dois containers:

- `p4sim`: recebe os frames enviados pelo Windows e publica no socket SHM.
- `i4-dev`: lê os frames do socket e executa o pipeline de reconhecimento.

### 4.2. Iniciar a webcam no Windows

Em um terminal PowerShell, na pasta onde está `webcam_win_server.py`:

```powershell
py .\webcam_win_server.py --camera 0 --width 640 --height 480 --fps 25 --port 8765
```

Parâmetros:

- `--camera 0`: seleciona a primeira câmera disponível.
- `--width 640`: largura dos frames.
- `--height 480`: altura dos frames.
- `--fps 25`: taxa de captura.
- `--port 8765`: porta HTTP utilizada para enviar os frames ao `p4sim`.

O serviço `p4sim` precisa estar em execução antes de iniciar o envio.

### 4.3. Acompanhar a execução

Para acompanhar o processamento do I4:

```bash
docker compose logs -f i4-dev
```

Para verificar o recebimento dos frames pelo simulador:

```bash
docker compose logs -f p4sim
```

Procure pela mensagem que confirma o recebimento do primeiro frame.

Para sair do acompanhamento dos logs, pressione `Ctrl+C`. Isso não encerra os containers.

### 4.4. Verificar o socket SHM

Com o `p4sim` em execução e pelo menos um frame enviado:

```bash
docker compose exec i4-dev \
  gst-launch-1.0 shmsrc socket-path=/run/ods/p4_file_shm ! fakesink num-buffers=5
```

Esse teste verifica se o GStreamer consegue ler cinco buffers do socket.

## 5. Execução real no Jetson

Neste modo, o P4 deve estar executando nativamente no Jetson, responsável pela captura real da câmera IMX519.

O container I4 não executa o P4: ele apenas acessa os recursos compartilhados pelo host.

### 5.1. Verificar o P4

Antes de iniciar o I4:

1. Verifique se o P4 está executando.
2. Verifique se a câmera IMX519 está funcionando.
3. Verifique se o socket SHM do P4 foi criado.
4. Confirme se o caminho do socket corresponde ao caminho montado no container.

O serviço `i4` utiliza:

```yaml
ipc: host
volumes:
  - /tmp:/tmp
```

Assim, o container compartilha o namespace IPC do host e consegue acessar os sockets disponibilizados em `/tmp`.

### 5.2. Iniciar o I4

Com o P4 já em execução:

```bash
docker compose --profile jetson up -d --build i4
```

O container executa:

```bash
python -m pipeline.live.ao_vivo \
  --model /models/model_versao_final.pt \
  --publish \
  --expr-model models/expression_model_v1.pt \
  --source imx519
```

O pipeline utiliza o modelo de sinais e o modelo de expressões configurados no comando.

### 5.3. Acompanhar a execução

```bash
docker compose logs -f i4
```

Para verificar o estado dos containers:

```bash
docker compose ps
```

## 6. Testes e validação do Kafka

Os comandos abaixo verificam a conexão com o broker e permitem acompanhar as mensagens publicadas.

### 6.1. Verificar os tópicos disponíveis

No ambiente de desenvolvimento:

```bash
docker compose exec i4-dev python3 -c "from confluent_kafka.admin import AdminClient; from ods_bus.client import bootstrap_servers; print(sorted(AdminClient({'bootstrap.servers': bootstrap_servers()}).list_topics(timeout=10).topics))"
```

No Jetson:

```bash
docker compose exec i4 python3 -c "from confluent_kafka.admin import AdminClient; from ods_bus.client import bootstrap_servers; print(sorted(AdminClient({'bootstrap.servers': bootstrap_servers()}).list_topics(timeout=10).topics))"
```

O comando imprime os tópicos existentes no broker Kafka.

### 6.2. Monitorar mensagens do I4

No desenvolvimento:

```bash
docker compose exec i4-dev python3 -m ods_bus.debug tail ods.i4.sign ods.i4.facial_marker --max 30 --timeout 120
```

No Jetson:

```bash
docker compose exec i4 python3 -m ods_bus.debug tail ods.i4.sign ods.i4.facial_marker --max 30 --timeout 120
```

O comando acompanha as mensagens dos tópicos:

- `ods.i4.sign`: mensagens relacionadas aos sinais reconhecidos.
- `ods.i4.facial_marker`: mensagens relacionadas aos marcadores de expressão facial.

Parâmetros:

- `--max 30`: limita a quantidade de mensagens exibidas.
- `--timeout 120`: define o tempo máximo de espera em segundos.

### 6.3. Publicar uma amostra sem câmera

É possível testar a publicação no Kafka sem executar a câmera ou o pipeline de reconhecimento.

```bash
docker compose --profile dev run --rm --no-deps i4-dev \
  python3 -m pipeline.publica_amostra \
  --parquet lexicon/lexicon-Aluno.parquet \
  --confidence 0.90
```

Esse comando cria um container temporário a partir da configuração de `i4-dev`, executa a publicação da amostra e remove o container ao terminar.

Não depende do `p4sim`, pois utiliza `--no-deps`.

## 7. Comandos gerais do Docker Compose

### Consultar containers

```bash
docker compose ps
```

### Consultar logs

Todos os serviços:

```bash
docker compose logs -f
```

Somente o I4 real:

```bash
docker compose logs -f i4
```

Somente o I4 de desenvolvimento:

```bash
docker compose logs -f i4-dev
```

Somente o P4 simulado:

```bash
docker compose logs -f p4sim
```

### Entrar em um container

No desenvolvimento:

```bash
docker compose exec i4-dev bash
```

No Jetson:

```bash
docker compose exec i4 bash
```

### Parar containers

```bash
docker compose stop
```

Para parar os serviços dos dois perfis explicitamente:

```bash
docker compose --profile dev --profile jetson stop
```

O comando `stop` mantém os containers e volumes, permitindo iniciá-los novamente com `start`.

### Iniciar containers existentes

```bash
docker compose start
```

### Reiniciar um serviço

```bash
docker compose restart i4
docker compose restart i4-dev
```

O restart não reconstrói a imagem.

### Reconstruir e recriar um serviço

Após alterações no código ou no Dockerfile:

```bash
docker compose up -d --build i4
```

Ou:

```bash
docker compose up -d --build i4-dev
```

### Remover containers e rede

```bash
docker compose down
```

Os volumes nomeados são preservados por padrão.

Para remover também os volumes:

```bash
docker compose down -v
```

**Cuidado:** essa operação apaga os dados armazenados nos volumes do projeto, incluindo volumes como `trajectories`, caso estejam declarados.

## 8. Limpeza e espaço em disco

Consultar o espaço disponível:

```bash
df -h
```

Consultar o uso de espaço do Docker:

```bash
docker system df
```

Remover imagens não utilizadas:

```bash
docker image prune -f
```

Remover cache de build:

```bash
docker builder prune -f
```

Limpeza geral:

```bash
docker system prune -a --volumes -f
```

**Atenção:** `docker system prune -a --volumes -f` é um comando agressivo. Ele remove recursos não utilizados, incluindo volumes elegíveis. Não execute se houver dados que precisam ser preservados.

## 9. Resumo rápido de execução

### PC — Desenvolvimento

Terminal WSL2:

```bash
docker compose --profile dev up -d --build p4sim i4-dev
```

Terminal Windows:

```powershell
py .\webcam_win_server.py --camera 0 --width 640 --height 480 --fps 25 --port 8765
```

Monitoramento no WSL2:

```bash
docker compose logs -f i4-dev
```

### Jetson — Execução real

Com o P4 nativo já executando:

```bash
docker compose --profile jetson up -d --build i4
```

Monitoramento:

```bash
docker compose logs -f i4
```

### Encerramento

```bash
docker compose --profile dev --profile jetson stop
```

O encerramento dos containers não exige remover as imagens ou os volumes. Isso permite reutilizar o ambiente na próxima execução sem reconstruir tudo.