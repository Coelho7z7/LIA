<div align="center">

<img src="web/logo.png" alt="Logo da LIA" width="88" />

# LIA

**Uma IA pessoal feita do zero, que conversa no tom de um amigo e faz coisas no seu PC.**
Tokenizador, Transformer, treino, uso de ferramentas e interface: tudo escrito à mão, sem modelo pronto.

[![Testes](https://github.com/Coelho7z7/LIA/actions/workflows/testes.yml/badge.svg)](https://github.com/Coelho7z7/LIA/actions/workflows/testes.yml)
![Python](https://img.shields.io/badge/Python_3-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![JavaScript](https://img.shields.io/badge/JavaScript-F7DF1E?logo=javascript&logoColor=black)
![Cloudflare Pages](https://img.shields.io/badge/Cloudflare_Pages-F38020?logo=cloudflarepages&logoColor=white)
[![Licença MIT](https://img.shields.io/badge/licença-MIT-blue)](LICENSE)

[Testar no navegador](https://lia-ai.pages.dev) · [O que ela faz](#o-que-ela-sabe-fazer) · [Começo rápido](#começo-rápido)

<br />

<img src="docs/screenshots/conversa.webp" alt="Conversa com a LIA: ela cumprimenta, calcula 15% de 200 com a ferramenta de cálculo, diz a data e conta uma piada" width="100%" />

<sub>Conversa de verdade na versão web, com o modelo rodando dentro do navegador.</sub>

</div>

## Sobre

A LIA é uma assistente que abre apps, sites e pastas, pesquisa, calcula, cria lembretes, anota, controla volume e música, vê o clima e guarda coisas sobre você. Ela tem ~28 milhões de parâmetros e foi treinada do zero numa RTX 3050 de 6 GB.

Nenhum modelo pronto, nenhum peso pré-treinado de terceiros: o PyTorch só fornece tensores e gradientes. Ela roda inteira na sua máquina (só o clima consulta a internet).

## Testar no navegador

A versão web, em **[lia-ai.pages.dev](https://lia-ai.pages.dev)**, roda o mesmo modelo dentro do navegador, num motor em JavaScript escrito para ele. Na primeira visita ela baixa o modelo (~53 MB) e depois funciona sem servidor nenhum: a conversa, a memória e as notas ficam no seu navegador.

Na web, as ferramentas que mexem no PC (apps, pastas, volume, mídia e bloquear) ficam de fora. As outras funcionam, e os sites abrem numa aba nova.

## O que ela sabe fazer

| Pedido (do seu jeito) | Ferramenta | Pede confirmação? |
|---|---|---|
| "abre o spotify", "bora abrir o vscode" | `abrir_app`: procura nos apps do menu Iniciar | sim |
| "entra no youtube", "abre o site exemplo.com" | `abrir_site` | sim |
| "pesquisa receita de bolo", "quem foi Santos Dumont?" | `pesquisar` (Google) | sim |
| "toca lofi no youtube" | `youtube` | sim |
| "abre a pasta de downloads" | `abrir_pasta` | sim |
| "bloqueia o pc" | `bloquear` | sim |
| "que horas são?", "que dia é hoje?" | `hora`, `data` | não |
| "quanto é 15% de 200?", "raiz de 144" | `calcular` (seguro, sem `eval`) | não |
| "me lembra de tirar a pizza em 10 minutos", "timer de meia hora" | `lembrete` (notificação do Windows com "Adiar" e "Ok") | não |
| "anota aí: comprar leite", "lê minhas notas" | `anotar`, `ver_notas` | não |
| "meu nome é Ana", "qual é meu nome?" | `lembrar`, `recordar` | não |
| "aumenta o volume", "próxima música" | `volume`, `midia` | não |
| "como tá o tempo em Recife?" | `clima` (Open-Meteo, sem chave) | não |

Perguntas de conhecimento geral ela **não inventa**: admite que é pequena e abre uma
pesquisa. Para conversa, segue o tom do prompt de personalidade: leve, direta,
parceira, sem "Ótima pergunta!" e sem "Espero ter ajudado!".

## Como funciona

```
você digita ──► tokenizador BPE ──► Transformer (KV cache) ──► 1º token decide:
                                                               │
                         ┌─────────── texto ◄──────────────────┤
                         │                                     └─► <|call|> abrir_app: spotify
                         ▼                                               │
                    resposta em                          valida ► confirma? ► executa (tools.py)
                    streaming                                            │
                         ▲                                   <|result|> ok: abri Spotify
                         └────── o modelo comenta o resultado ◄──────────┘
```

- **A decisão de usar ferramenta é do modelo.** O código só valida: ferramentas
  inventadas são rejeitadas, e não existe ferramenta de "rodar comando". Na pior das
  hipóteses ela abre o app errado, e é por isso que ações que abrem coisas pedem
  confirmação (desligue com `/auto` ou no Ajustes da interface web).
- **Ruído de propósito.** As conversas de treino vêm sem acento, sem pontuação, com
  "vc", "pfv" e erros de digitação, porque é assim que a gente escreve.
- **Nomes inventados.** Um terço dos pedidos de app usa nomes que não existem
  ("abre o Pixdex Studio"), então ela aprende a *copiar* o nome que você disser em
  vez de decorar uma lista.
- **Teste honesto.** Uma em cada quatro frases e nomes fica fora do treino e só é
  usada pelo `eval.py`. Se o número lá for alto, ela generalizou de verdade.
- **Treino só nas falas dela.** A perda ignora o que o usuário e as ferramentas
  dizem, então ela não aprende a "falar pelo usuário".
- **Segurança da interface web.** Só escuta em `127.0.0.1` e exige um token
  aleatório por sessão, então um site aberto no navegador não consegue mandá-la abrir
  coisas. O que você digita nunca vira token especial, ou seja, digitar `<|call|>`
  não finge uma chamada de ferramenta.

## Resultados

Medidos no `eval.py`, com 920 pedidos que o modelo **nunca viu** no treino:

| modelo | rota | ferramenta | argumento | fidelidade |
|---|---|---|---|---|
| small, 60k conversas, CPU (`treino-v3`) | 95% | 86% | 65% | 96% |
| medium, 400k conversas, 1h GPU | 96% | 87% | 67% | 96% |
| + BPE-dropout + moldes só de treino, 600k, 2h | 99% | 94% | 87% | 99% |
| + 1,2M conversas, 22 mil passos | 99% | 97% | 89% | 99% |
| + conversa pura (negativos), `treino-v7` | 99% | 97% | 90% | 99% |

Com o [conselho interno](#o-conselho), em que vários papéis propõem a resposta e uma revisora confere:

| | rota | ferramenta | argumento | papo que não vira ferramenta | lembrete | pergunta geral |
|---|---|---|---|---|---|---|
| `treino-v7` sozinho | 99% | 97% | 90% | 85% | 60% | 68% |
| `treino-v7` + conselho | 99% | 98% | 94% | 98% | 100% | 88% |

## Stack

| Parte | Tecnologia |
| --- | --- |
| Modelo | Transformer estilo Llama (RMSNorm, RoPE, SwiGLU, KV cache), escrito do zero sobre o PyTorch |
| Tokenizador | BPE em nível de bytes, próprio, com BPE-dropout e tokens especiais de conversa |
| Treino | Pré-treino nos seus textos e SFT só nas falas dela, numa RTX 3050 6 GB |
| Ferramentas | Python puro, com calculadora segura (sem `eval`) e confirmação para o que abre coisas |
| Interface | `web.py` (servidor local só em `127.0.0.1`, com token por sessão) e `web/index.html` |
| Versão web | Motor em JavaScript num Web Worker, com os pesos em f16 ou int8, no Cloudflare Pages |
| Testes | `test_ia.py` (mecânica, com modelo minúsculo) e paridade das ferramentas Python × JavaScript, no GitHub Actions |

## Começo rápido

```powershell
$py = "$env:USERPROFILE\.venvs\mini-gpt\Scripts\python.exe"

& $py web.py          # interface no navegador (http://127.0.0.1:7860)
& $py chat.py         # ou no terminal
```

Em outro computador: `python -m venv .venv`, `pip install -r requirements.txt` e baixe o modelo pronto (não precisa treinar):

```powershell
gh release download treino-v7 --repo Coelho7z7/LIA --dir out
```

Para treinar de novo do começo (gera dados, tokeniza, treina e avalia):

```powershell
& $py treinar.py --nome Lia --minutos-chat 90
```

Para rodar os testes (não precisam de modelo treinado):

```powershell
python test_ia.py
python webapp/test/ferramentas.py; node webapp/test/ferramentas.js
```

<details>
<summary><strong>Arquivos</strong></summary>

| Arquivo | O que faz |
|---|---|
| `tokenizer.py` | BPE em nível de bytes + tokens especiais de conversa (`<\|user\|>`, `<\|call\|>`...) |
| `model.py` | Transformer estilo Llama: RMSNorm, RoPE, SwiGLU, KV cache, amostragem top-k/top-p |
| `tools.py` | As ferramentas, a busca de apps instalados e a calculadora segura |
| `make_dialogues.py` | Gera milhares de conversas de treino no tom da personalidade |
| `prepare.py` | Treina o tokenizador e transforma textos e conversas em tokens |
| `train.py` | Treino em duas etapas: pré-treino (seus textos) e chat (SFT) |
| `agent.py` | O "cérebro": histórico, KV cache entre turnos, chamada de ferramentas |
| `conselho.py` | Vários papéis propõem a fala, uma revisora critica e a Lia decide (veja abaixo) |
| `agentes.py` | Os agentes que você cria: função, ferramentas, rotinas com horário (veja abaixo) |
| `chat.py` / `web.py` | Interface no terminal / no navegador (`web/index.html`) |
| `eval.py` | Mede acerto em pedidos que o modelo nunca viu |
| `treinar.py` | Roda tudo em sequência |
| `test_ia.py` | Testes da mecânica (não precisa de modelo treinado) |
| `generate.py` | Continua texto com o modelo base (pré-treino) |
| `export_web.py` / `build_web.py` | Exportam os pesos e montam o site da versão web (`webapp/`) |

</details>

<details id="o-conselho">
<summary><strong>O conselho (vários papéis debatem antes de responder)</strong></summary>

Em vez de uma resposta só, vários papéis propõem a próxima fala, uma revisora aponta os
problemas e a Lia junta tudo e decide. Roda por dentro, sem aparecer na interface; vem
ligado (desligue em Configurações → "Conselho interno", com `/conselho` no terminal ou com
`--sem-conselho`). No terminal, `--debate` mostra o debate antes de cada resposta: os
papéis respondem e reagem uns aos outros, com os bastidores de cada um (a chance que o
modelo deu, os trechos que a Copista testou, o placar).

As falas dos papéis são frases prontas preenchidas com o que cada um fez de verdade: com
~28M parâmetros, o modelo não consegue escrever o debate sozinho. Pelo mesmo motivo, cada
papel é um jeito diferente de usar o **mesmo modelo** e a crítica é feita por regras
conferidas nos dados:

| Papel | O que faz |
|---|---|
| Direta | o que o modelo faria sozinho |
| Cética | defende o caminho contrário: se a Direta quer ferramenta, propõe só conversar (e vice-versa) |
| Exploradora | sorteia outra versão no mesmo caminho (outra ferramenta, outro argumento, outra frase) |
| Copista | testa cada trecho do que você digitou como argumento e fica com o mais provável para o modelo |
| Revisora | não propõe: confere a ferramenta, se o argumento é um trecho do pedido, se o pedido fala de volume mesmo... |
| Lia | junta: chance que o modelo dá a cada caminho + votos + notas da revisora |

As regras da Revisora vêm de medir os dados de treino: o argumento de `pesquisar`,
`abrir_app`, `lembrete` etc. é **sempre** um trecho seguido do pedido, e pedidos de
volume, mídia, hora, clima etc. falam do assunto em mais de 99% dos casos. Então
"descoriu" (quando você escreveu "descobriu") e "bem também" virando "aumenta o volume"
são erros do modelo, e o conselho troca por outra proposta.

Só a primeira fala depois da sua mensagem passa pelo conselho (é ali que se decide entre
conversar e usar ferramenta). Custa algumas passadas a mais do modelo por mensagem.

No `eval.py` (os mesmos 920 casos nunca vistos), `python eval.py --conselho`:

| | rota | ferramenta | argumento | papo que não vira ferramenta | lembrete | pergunta geral |
|---|---|---|---|---|---|---|
| `treino-v7` sozinho | 99% | 97% | 90% | 85% | 60% | 68% |
| `treino-v7` + conselho | 99% | 98% | 94% | 98% | 100% | 88% |

Nenhum tipo de pedido piorou. O que sobra é quase todo do próprio modelo preferir uma
versão mais curta do pedido ("youtube: o espaço" em vez de "documentário sobre o espaço").

</details>

<details>
<summary><strong>Seus agentes (no modelo do Grok Bot)</strong></summary>

A interface segue o [Grok Bot](https://docs.x.ai/grok-bot): a lateral é a lista de colegas
(busca, **Novo**, a Lia e os agentes e grupos que você cria, com prévia, hora e não lidas);
o centro é a conversa, **uma só por colega, contínua**; a direita mostra os detalhes dele.

**Criar:** "Novo" → "Criar novo agente", ou um dos colegas sugeridos (Música, Apps,
Pesquisa, Agenda, Tempo), que só preenchem o perfil. Cada agente tem:

- **nome, rótulo** (o trabalho principal) **e descrição** (como trabalha e as regras que
  sempre valem), e um **avatar** (cor e forma, com olhinhos que piscam);
- **ferramentas** que ele pode usar; pedido fora delas é **repassado** a quem cuida: o
  agente manda "Olá, Apps! Me pediram “abre o spotify”, mas abrir app é com você." no chat
  do outro, que faz e volta avisando ("Pronto, Música! Abri Spotify.");
- **rotinas com horário** (ex.: "todo dia às 22:00: `volume: menos`"), que o `web.py` roda
  sozinho e posta na conversa. Nos detalhes: **fazer um teste**, **pausar/ativar**, editar,
  apagar e ver as **20 últimas execuções**. Na caixa de texto, `/nome da rotina` roda na hora.

**Cada um sabe o que faz e o que os outros fazem:** "quem é você?", "o que o Apps faz?",
"quem toca música?", "quem são vocês?" são respondidas pelo perfil de cada um (o modelo,
sozinho, só saberia dizer que é "um Transformer treinado do zero").

**Aprovações:** abrir apps, sites e pesquisas mostra um cartão **Permitir uma vez /
Sempre permitir / Negar**. "Sempre permitir" vale só para aquele agente e aquela ferramenta
(dá para desfazer nos detalhes).

**Grupos:** "Novo" → "Novo grupo", de 2 a 6 colegas. Escrevendo normalmente, responde quem
tem a ferramenta que o pedido precisa; **@nome** chama alguém, **@todos** chama todo mundo e
**Responder** numa mensagem fala com quem a escreveu. Como no Grok Bot, a aprovação não
aparece no grupo: o cartão vai para o chat de quem pediu, e depois ele avisa no grupo.

**Menu ⋯** (no colega, ou clique com o botão direito): editar perfil, fixar no topo,
duplicar, ocultar da barra lateral (as rotinas continuam), limpar conversa, apagar. Dá para
**reagir** e **responder** a qualquer mensagem; os agentes (não a Lia) reagem às suas
(👀 lendo, 👍 feito, 👉 repassado, 😕 erro). O microfone dita a mensagem.

O modelo é o mesmo para todos (a Lia): o perfil define o que cada agente **pode** fazer e o
que ele sabe sobre a equipe. Os agentes ficam em `memoria/agentes.json` (fora do git); as
conversas e os grupos ficam no navegador. Habilidade nova de verdade (ler e-mail, por
exemplo) ainda é uma ferramenta nova em `tools.py`, exemplos no `make_dialogues.py` e um
treino novo. Ficaram de fora do Grok Bot o computador na nuvem de cada bot, "ensinar uma
tarefa" gravando a tela e a memória que aprende o seu jeito.

</details>

<details>
<summary><strong>Treino na GPU (a receita do modelo atual)</strong></summary>

O modelo em `out/` (release `treino-v7`) tem ~28 milhões de parâmetros e foi treinado
do zero numa RTX 3050 6 GB em ~3h40. Para refazer (em pastas separadas, sem mexer no
`out/`):

```powershell
.venv\Scripts\python make_dialogues.py --n 1200000 --foco-copia 2 --out data_v8/conversas/sinteticas.jsonl
.venv\Scripts\python prepare.py --conversas data_v8/conversas --textos data_v8/textos --out out_v8 --bpe-dropout 0.1
.venv\Scripts\python train.py --stage sft --data out_v8 --out out_v8 --preset medium --batch-size 32 --max-iters 22000 --save-last
.venv\Scripts\python eval.py --ckpt out_v8/chat.pt
```

(`make_dialogues.py` em vários processos com `--seed` diferentes e `--out` diferentes
na mesma pasta gera bem mais rápido; o `prepare.py` lê todos os `.jsonl` dela.)

A evolução de cada versão está em [Resultados](#resultados).

O que mais fez diferença:

- **BPE-dropout** (`--bpe-dropout`). Um BPE normal cria pedaços "intermediários" que
  quase nunca aparecem nos dados: ~18% do vocabulário ficava sem treino, e palavras
  novas caem justamente neles ("pagode" virava "pagAdmin"). Pulando fusões ao acaso no
  treino, o modelo vê e aprende todos os pedaços. Copiar tokens raros foi de 3% para 86%.
- **Moldes extras só de treino** (`TRAIN_ONLY` em `make_dialogues.py`): mais jeitos de
  pedir a mesma coisa, sem tocar nos casos do teste (o `eval.py` continua idêntico).
- **Conversa pura** (`SMALLTALK_TRAIN`): frases que parecem pedido mas são papo
  ("perdi o sono", "essa música é boa"). Sem elas, a IA mutava o volume quando você
  dizia que perdeu o sono.
- Mais dados ajudam, mas sozinhos quase nada: o ganho veio de *quais* dados.

</details>

<details>
<summary><strong>Versão web: exportar e publicar</strong></summary>

```powershell
python export_web.py --ckpt out_v9/chat.pt     # pesos -> webapp/modelo (f16, ou --dtype i8 pela metade do tamanho)
python build_web.py                             # site -> webapp/dist
npx wrangler pages deploy webapp/dist --project-name lia-ai
```

A interface é a mesma do `web.py`: só a função `api()` muda, para falar com o `webapp/backend.js`, o "servidor" que roda dentro da própria página. O modelo roda num Web Worker (`webapp/engine/`), e os pesos vão em pedaços de até 24 MiB, o limite do Cloudflare Pages.

</details>

<details>
<summary><strong>Deixando ela melhor</strong></summary>

0. **Marque os erros dela.** Na interface, passe o mouse numa resposta e clique em
   **errou?**: a conversa vai para `data/feedback/erros.jsonl` (fora do git e fora do
   treino). Depois corrija a resposta e mova o exemplo certo para `data/conversas/`.

1. **Escreva conversas suas** em `data/conversas/minhas.jsonl` (uma por linha):

   ```json
   {"messages": [{"role": "user", "content": "e aí, bora codar?"}, {"role": "assistant", "content": "Bora! Abro o VS Code?"}]}
   {"messages": [{"role": "user", "content": "abre meu jogo"}, {"role": "call", "content": "abrir_app: Valorant"}, {"role": "result", "content": "ok: abri VALORANT"}, {"role": "assistant", "content": "Valorant aberto. Boa partida!"}]}
   ```

   Papéis: `user`, `assistant`, `call` (`ferramenta: argumento`) e `result` (`ok: ...`
   ou `erro: ...`). Exemplos seus valem mais que os sintéticos.
2. **Dê textos para ela ler** em `data/textos/*.txt` (anotações, livros em domínio
   público, conversas exportadas). O `treinar.py` faz o pré-treino com eles antes do
   chat, e ela ganha vocabulário e fluência.
3. **Mais tempo de treino** (`--minutos-chat 180`) ou **modelo maior** (`--preset
   medium`, de preferência com GPU NVIDIA).
4. **Nova ferramenta:** escreva uma função com `@tool("nome", "descrição")` em
   `tools.py`, adicione exemplos de pedido em `make_dialogues.py` e treine de novo.
5. **Outro nome/personalidade:** `treinar.py --nome Nina --regerar`. As respostas
   ficam em `SMALLTALK` e nas listas `R_*` de `make_dialogues.py`. As frases foram
   escritas com a IA no feminino ("a Lia"); se trocar para um nome masculino, ajuste.

</details>

<details>
<summary><strong>Lendo o treino</strong></summary>

- `loss`: o quanto o modelo se surpreende com a resposta certa. Chute aleatório ≈
  `ln(4096)` ≈ 8,3. Abaixo de 1 já é bom para chat.
- `train` caindo e `val` subindo = está decorando. Pare, use mais dados ou aumente
  o `--dropout`.
- `out/log_sft.csv` guarda as perdas para você plotar.

</details>

## Limites (sendo sincero)

- Com ~28 milhões de parâmetros treinados numa placa de vídeo de entrada, ela é ótima em **pedidos
  práticos** e **conversa curta** no tom da personalidade. Não espere raciocínio,
  conhecimento geral ou textos longos coerentes: para isso seriam bilhões de
  parâmetros e muitos dados.
- O bate-papo é em grande parte "decorado" das conversas de treino. Ela recombina,
  mas não cria ideias novas.
- Lembretes vivem enquanto o chat/web estiver aberto. As rotinas dos agentes também só
  rodam com o `web.py` aberto (se o PC estava dormindo, rodam com até 1h de atraso).
- Feito para Windows (menu Iniciar, teclas de mídia, pastas do sistema). Em Linux/Mac
  a conversa funciona, mas várias ferramentas ficam limitadas.

## Licença

Código sob a [licença MIT](LICENSE).

## Autor

Feito por **Matheus Henrique Coelho Lopes**.

[![GitHub](https://img.shields.io/badge/GitHub-Coelho7z7-181717?logo=github)](https://github.com/Coelho7z7)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Matheus_Henrique-0A66C2?logo=linkedin)](https://www.linkedin.com/in/matheus-henrique-390458440/)
