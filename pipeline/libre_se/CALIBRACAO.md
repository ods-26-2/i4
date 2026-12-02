# Calibração do modo CALIBRADO (reconhecimento por DTW)

Cada pessoa do grupo grava os próprios exemplos de cada palavra. O
reconhecimento ao vivo depois compara o sinal com os exemplos de **todos**
que calibraram, então qualquer um de nós é reconhecido, sem precisar trocar
de perfil durante a apresentação.

Não é a ferramenta de treino do modelo geral — não precisa de GPU nem
demora: é gravação + comparação direta (DTW), tudo roda no seu PC normal.

## 1. Preparar o ambiente

```powershell
cd D:\caminho\para\ODS
python -m pip install opencv-python mediapipe numpy
```

(Não precisa de `scikit-learn`/`xgboost` — isso é só para o modelo geral,
não para o modo CALIBRADO. Se o seu PC tiver mais de um Python instalado,
use sempre o mesmo em todos os comandos abaixo - troque `python` pelo
caminho completo, ex.: `"C:\Users\...\python.exe"`.)

## 2. Calibrar

```powershell
python -m pipeline.live.calibrar_libre_se --usuario SEU_NOME --camera 0 --preview
```

- `--usuario SEU_NOME`: **use seu primeiro nome, sem espaço nem acento**
  (ex.: `joao`, `maria`, `lucas`) — cada pessoa usa um nome diferente.
- `--camera 0`: índice da webcam (0, 1, 2...). Se for usar o celular como
  câmera (DroidCam via WiFi): `--camera http://IP_DO_CELULAR:4747/video`.
- `--preview`: abre a janela mostrando a câmera (recomendado, mas opcional).

O programa pede cada palavra do vocabulário 5 vezes: faça o sinal e
**abaixe a mão** para terminar aquela repetição. Teclas:

| Tecla | Ação |
|---|---|
| `N` / `P` | pula para a próxima / anterior palavra |
| `D` | desfaz o último exemplo (se saiu errado) |
| `Q` | sai (retoma de onde parou na próxima vez que rodar) |

São 65 palavras × 5 repetições = **325 gravações**. Pode parar e continuar
depois — ele sempre retoma da palavra que ainda não completou.

No final de cada palavra, se aparecer `PARECIDOS: 'x' e 'y'`, essas duas
ficaram parecidas demais entre si — vale regravar uma delas tentando
diferenciar mais o movimento.

## 3. Subir sua calibração

Isso cria a pasta `pipeline/libre_se/calibracao/SEU_NOME/` (só números —
coordenadas de mão e corpo, nenhuma imagem). Suba só isso:

```powershell
git add pipeline/libre_se/calibracao/SEU_NOME/
git commit -m "Calibracao do SEU_NOME"
git push
```

Antes do próximo passo, confira que não subiu nada de outra pessoa por
engano:

```powershell
git status
```

## 4. Pegar a calibração de quem já fez

```powershell
git pull
```

Cada pessoa calibra numa pasta separada (`calibracao/<usuario>/`), então
não tem conflito de merge entre calibrações diferentes.

## 5. Testar todo mundo junto (sem publicar ainda)

Depois que todos tiverem calibrado, comitado e puxado o repositório
atualizado, qualquer um testa com os perfis de todos combinados:

```powershell
python -m pipeline.live.ao_vivo_calibrado --camera 0 --usuarios joao,maria,lucas --preview
```

Sem `--publish`, ele só imprime no terminal o que reconheceu — serve para
conferir se está funcionando bem para os três antes de ligar de verdade.

## 6. Publicar (I4 -> Kafka -> S6)

Quando a conferência acima estiver boa, adiciona `--publish`:

```powershell
python -m pipeline.live.ao_vivo_calibrado --camera 0 --usuarios joao,maria,lucas --publish
```

Isso manda os sinais reconhecidos pro barramento Kafka, exatamente como o
`ao_vivo.py` já faz hoje — o S6 na nuvem recebe sem precisar mudar nada do
lado dele.

## Vocabulário

As 65 palavras calibradas estão em `pipeline/libre_se/vocabulario.txt` (as
mesmas do modelo de PALAVRAS treinado, MINDS + LIBRAS-EQT-UECE). Para
adicionar ou remover alguma, edite esse arquivo (uma palavra por linha,
sem espaço — use `_` para compostas) e rode a calibração de novo; ele só
pede as palavras novas.
