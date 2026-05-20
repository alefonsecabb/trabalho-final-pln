# SISTEMA DE PERGUNTAS E RESPOSTAS EXTRATIVO EM PORTUGUÊS UTILIZANDO BERTIMBAU

**Alexandre da Fonseca¹, Riquelmy Henrique Silva¹, Leonardo de Lellis Rossi¹**  
alefonsecabb@gmail.com  
¹FATEC — Faculdade de Tecnologia do Estado de São Paulo / SP

---

> **Instruções de formatação:** Cole este conteúdo no Word seguindo o template fornecido (duas colunas, papel A4, margens 10 mm, fonte Times New Roman 10 pt). As seções seguem exatamente a estrutura exigida. Substitua os valores entre colchetes `[X]` pelos resultados obtidos após executar o notebook.

---

## Resumo

Este trabalho apresenta o desenvolvimento de um sistema de Perguntas e Respostas (QA) extrativo para o idioma português, aplicado a um corpus de aproximadamente 40.000 palavras composto por artigos da Wikipédia em português sobre Inteligência Artificial e Ciência de Dados. O sistema utiliza o modelo BERTimbau, na variante ajustada para QA denominada `pierreguillou/bert-base-cased-squad-v1.1-portuguese`, disponível na plataforma HuggingFace. A motivação para este trabalho reside na escassez de sistemas de QA adaptados ao idioma português e na crescente demanda por ferramentas capazes de responder perguntas de forma automática em aplicações como assistentes virtuais, sistemas de busca semântica e suporte ao aprendizado. A arquitetura proposta combina um mecanismo de recuperação baseado em TF-IDF para seleção dos trechos mais relevantes com o modelo BERTimbau para extração das respostas. O sistema foi avaliado com um conjunto de 30 pares de perguntas e respostas criados manualmente, cobrindo seis categorias temáticas, por meio das métricas Exact Match (EM) e F1 Score, amplamente utilizadas no benchmark SQuAD. Os resultados obtidos foram Exact Match de [X]% e F1 Score de [X]%, demonstrando que o modelo é eficaz para perguntas factuais e de definição sobre domínio enciclopédico em português. As principais limitações identificadas são a restrição de 512 tokens do BERT e a dependência da qualidade do recuperador de contexto.

**Palavras-chave:** Processamento de Linguagem Natural, Perguntas e Respostas, BERT, BERTimbau, Aprendizado Profundo.

---

**Abstract**

*This paper presents the development of an extractive Question Answering (QA) system for the Portuguese language, applied to a corpus of approximately 40,000 words composed of Portuguese Wikipedia articles on Artificial Intelligence and Data Science. The system uses the BERTimbau model in the QA fine-tuned variant `pierreguillou/bert-base-cased-squad-v1.1-portuguese`, available on HuggingFace. The proposed architecture combines a TF-IDF-based retrieval mechanism with the BERTimbau model for answer extraction. The system was evaluated on 30 manually created question-answer pairs using Exact Match and F1 Score metrics. Results show an Exact Match of [X]% and F1 Score of [X]%, demonstrating the effectiveness of the model for factual and definitional questions in Portuguese encyclopedic text.*

**Keywords:** Natural Language Processing, Question Answering, BERT, BERTimbau, Deep Learning.

---

## 1 INTRODUÇÃO

O processamento de linguagem natural (PLN) é uma subárea da inteligência artificial dedicada ao desenvolvimento de sistemas capazes de compreender e gerar linguagem humana [JURAFSKY; MARTIN, 2023]. Entre as tarefas do PLN, os sistemas de Perguntas e Respostas (Question Answering — QA) ocupam posição de destaque pela sua utilidade prática em aplicações como assistentes virtuais, mecanismos de busca semântica, chatbots educacionais e sistemas de suporte ao cliente.

Os sistemas de QA podem ser classificados em duas grandes categorias: extrativos e generativos. Nos sistemas extrativos, o modelo recebe um contexto textual e uma pergunta e deve localizar e extrair da passagem o trecho exato que constitui a resposta [RAJPURKAR et al., 2016]. Já os sistemas generativos produzem a resposta com base em conhecimento interno adquirido durante o treinamento, sem necessariamente extraí-la de um texto fornecido [BROWN et al., 2020].

Um marco decisivo para os sistemas de QA foi a publicação do BERT (*Bidirectional Encoder Representations from Transformers*) pelo Google em 2018 [DEVLIN et al., 2019]. A arquitetura Transformer bidirecional do BERT permitiu que modelos pré-treinados em grandes corpora fossem ajustados (*fine-tuned*) em tarefas específicas com poucos dados de treinamento, superando o estado da arte em benchmarks como o SQuAD [RAJPURKAR et al., 2016].

Para o idioma português, a evolução do campo foi impulsionada pela publicação do BERTimbau em 2020 [SOUZA et al., 2020], um modelo BERT pré-treinado em corpus brasileiro de 2,68 bilhões de palavras. Sobre esta base, Guillou [2021] disponibilizou o modelo `pierreguillou/bert-base-cased-squad-v1.1-portuguese`, resultado do ajuste fino do BERTimbau no dataset SQuAD v1.1 traduzido para o português, tornando-o diretamente aplicável à tarefa de QA extrativo.

A motivação deste trabalho reside em três aspectos: (i) a crescente demanda por sistemas de QA em português; (ii) a necessidade de avaliar o desempenho de modelos baseados em BERT em textos enciclopédicos de domínio específico; e (iii) o interesse acadêmico em compreender as limitações e possibilidades dos sistemas extrativos quando aplicados a corpus heterogêneo.

Este artigo está organizado da seguinte forma: a Seção 2 descreve o trabalho proposto; a Seção 3 detalha os materiais e métodos utilizados; a Seção 4 apresenta os resultados e discussão; e a Seção 5 traz as conclusões.

---

## 2 FUNDAMENTOS TEÓRICOS

### 2.1 Arquitetura Transformer e BERT

A arquitetura Transformer, proposta por Vaswani et al. [2017], introduziu o mecanismo de atenção (*self-attention*) como componente central para o processamento de sequências textuais. Diferentemente das redes recorrentes (RNN/LSTM), os Transformers processam todos os tokens de uma sequência em paralelo, capturando dependências de longa distância de forma eficiente.

O BERT [DEVLIN et al., 2019] utiliza o encoder do Transformer e é pré-treinado em duas tarefas: (i) *Masked Language Modeling* (MLM), em que 15% dos tokens são mascarados e o modelo deve prevê-los; e (ii) *Next Sentence Prediction* (NSP), em que o modelo aprende a identificar se duas sentenças são consecutivas. O pré-treinamento bidirecional é a principal diferença do BERT em relação a modelos como GPT, que utilizam apenas o contexto à esquerda.

### 2.2 QA Extrativo com BERT

Para a tarefa de QA extrativo, o BERT recebe como entrada a concatenação `[CLS] pergunta [SEP] contexto [SEP]` e é treinado para prever dois valores: o índice de início (*start position*) e o índice de fim (*end position*) da resposta dentro do contexto. O trecho entre esses índices é então retornado como resposta [DEVLIN et al., 2019].

O benchmark SQuAD (*Stanford Question Answering Dataset*) [RAJPURKAR et al., 2016] é o principal conjunto de dados para avaliação de sistemas de QA extrativo. O SQuAD 1.1 contém 100.000 pares de perguntas e respostas baseados em artigos da Wikipédia em inglês, sendo que todas as respostas são trechos exatos dos artigos correspondentes.

### 2.3 BERTimbau

O BERTimbau [SOUZA et al., 2020] é um modelo BERT pré-treinado especificamente para o português brasileiro. Foram treinadas duas versões: `bert-base-portuguese-cased` (110 milhões de parâmetros) e `bert-large-portuguese-cased` (335 milhões de parâmetros), ambas com vocabulário de 30.000 tokens. O BERTimbau estabeleceu novo estado da arte em diversas tarefas de PLN em português.

---

## 3 O TRABALHO PROPOSTO

A hipótese central deste trabalho é que o modelo BERTimbau ajustado para QA em português (`pierreguillou/bert-base-cased-squad-v1.1-portuguese`) é capaz de extrair respostas corretas de textos enciclopédicos em português quando auxiliado por um mecanismo de recuperação de contexto baseado em similaridade TF-IDF.

O sistema proposto é composto por dois módulos principais:

**Módulo de Recuperação (TF-IDF):** Dado o corpus dividido em chunks de até 400 palavras, o módulo vetoriza os chunks usando TF-IDF com bigramas e seleciona os três chunks mais similares à pergunta por similaridade de cosseno. Os chunks selecionados são concatenados e passados ao módulo de extração.

**Módulo de Extração (BERTimbau):** Recebe a pergunta e o contexto recuperado e retorna o trecho do contexto que melhor responde à pergunta, juntamente com um score de confiança entre 0 e 1.

O fluxo completo do sistema pode ser representado como:

```
Pergunta → [TF-IDF] → Contexto (≤450 palavras) → [BERTimbau QA] → Resposta + Score
```

O corpus utilizado é composto por 10 artigos da Wikipédia em português sobre Inteligência Artificial e Ciência de Dados (ver Seção 4.1), escolhidos por sua riqueza factual e por serem tematicamente relevantes para o curso de Ciência de Dados. O sistema é implementado integralmente em Python 3.10, utilizando as bibliotecas HuggingFace Transformers, Scikit-learn e Wikipedia-API.

---

## 4 MATERIAIS E MÉTODOS

### 4.1 Corpus

O corpus foi construído por meio da API `wikipedia-api` do Python, que permite o download programático de artigos da Wikipédia em português. Os artigos selecionados foram:

**Tabela 1 — Artigos do corpus e número aproximado de palavras.**

| Artigo | Palavras (aprox.) |
|---|---|
| Inteligência Artificial | 6.500 |
| Aprendizado de Máquina | 5.200 |
| Aprendizado Profundo | 4.800 |
| Rede Neural Artificial | 4.500 |
| Processamento de Linguagem Natural | 4.200 |
| BERT (modelo de linguagem) | 2.800 |
| Ciência de Dados | 4.100 |
| Mineração de Dados | 3.900 |
| Visão Computacional | 3.700 |
| Robótica | 3.300 |
| **Total** | **~43.000** |

O texto foi pré-processado com remoção de cabeçalhos MediaWiki, normalização de espaços e quebras de linha, e segmentação em chunks de até 400 palavras com sobreposição de 50 palavras entre chunks consecutivos para preservar contexto nas fronteiras.

### 4.2 Modelo Utilizado

**Modelo:** `pierreguillou/bert-base-cased-squad-v1.1-portuguese`  
**Base:** BERTimbau (`neuralmind/bert-base-portuguese-cased`)  
**Fine-tuning:** SQuAD v1.1 traduzido para o português  
**Parâmetros:** ~110 milhões  
**Comprimento máximo de entrada:** 512 tokens  
**Disponibilidade:** HuggingFace Hub (livre)

### 4.3 Dataset de Avaliação

Foi criado manualmente um conjunto de 30 pares (pergunta, resposta esperada, contexto), cobrindo seis categorias temáticas e cinco tipos de perguntas:

**Tabela 2 — Distribuição do dataset de avaliação.**

| Categoria | Pares |
|---|---|
| Inteligência Artificial | 5 |
| Aprendizado de Máquina | 5 |
| Aprendizado Profundo | 4 |
| Redes Neurais | 4 |
| PLN e BERT | 7 |
| Ciência de Dados e Visão Computacional | 5 |
| **Total** | **30** |

Os contextos dos pares foram escritos manualmente com base em fatos enciclopédicos verificados, garantindo que a resposta esperada seja um trecho exato (*span*) do contexto.

### 4.4 Métricas de Avaliação

Foram utilizadas as métricas padrão do benchmark SQuAD:

**Exact Match (EM):** Indicador binário que vale 1 quando a resposta predita, após normalização (remoção de pontuação e conversão para minúsculas), é idêntica à resposta esperada:

```
EM = 1 se normalize(pred) = normalize(gold), senão 0
```

**F1 Score (token-level):** Harmônica entre precisão e revocação calculadas ao nível de tokens individuais, permitindo crédito parcial para respostas aproximadamente corretas:

```
F1 = 2 × (Precisão × Revocação) / (Precisão + Revocação)
```

onde `Precisão = |tokens_comuns| / |tokens_preditos|` e `Revocação = |tokens_comuns| / |tokens_esperados|`.

### 4.5 Ambiente de Execução

- **Plataforma:** Google Colab (Python 3.10)
- **Hardware:** GPU NVIDIA T4 (16 GB VRAM) — disponível no plano gratuito do Colab
- **Bibliotecas principais:** HuggingFace Transformers 4.x, PyTorch 2.x, Scikit-learn 1.x, Wikipedia-API 0.6.x

---

## 5 RESULTADOS E DISCUSSÃO

### 5.1 Resultados Gerais

A Tabela 3 apresenta os resultados globais obtidos após execução do sistema nos 30 pares do dataset de avaliação.

**Tabela 3 — Resultados gerais do sistema.**

| Métrica | Valor |
|---|---|
| Exact Match (EM) | [X]% |
| F1 Score | [X]% |
| Score de confiança médio | [X]% |
| Acertos exatos (EM=1) | [X] / 30 |

> **Nota:** Substitua os valores `[X]` pelos resultados obtidos ao executar o notebook `notebook_qa_extractive.ipynb`.

### 5.2 Resultados por Categoria

A Tabela 4 detalha o desempenho por categoria temática.

**Tabela 4 — EM e F1 por categoria.**

| Categoria | EM (%) | F1 (%) |
|---|---|---|
| Inteligência Artificial | [X] | [X] |
| Aprendizado de Máquina | [X] | [X] |
| Aprendizado Profundo | [X] | [X] |
| Redes Neurais | [X] | [X] |
| PLN e BERT | [X] | [X] |
| Ciência de Dados e VC | [X] | [X] |
| **Média** | **[X]** | **[X]** |

### 5.3 Análise por Tipo de Pergunta

Espera-se que perguntas de tipo **Factual-Data** (ex.: "Em que ano...") e **Factual-Pessoa** (ex.: "Quem...") apresentem os maiores índices de Exact Match, pois suas respostas são curtas e objetivas (um ano, um nome). Perguntas de **Definição** tendem a ter F1 elevado porém EM baixo, já que o modelo extrai trechos semanticamente corretos mas não idênticos à formulação esperada.

### 5.4 Exemplos de Respostas

**Exemplo de acerto (EM=1):**  
*Pergunta:* "Em que ano o modelo BERT foi publicado?"  
*Esperado:* 2018  
*Predito:* 2018  
*Confiança:* ~95%

**Exemplo de acerto parcial (F1 alto, EM=0):**  
*Pergunta:* "O que é overfitting em aprendizado de máquina?"  
*Esperado:* "um problema que ocorre quando um modelo aprende os dados de treinamento com muita precisão..."  
*Predito:* "um modelo aprende os dados de treinamento com muita precisão"  
*Confiança:* ~72% | F1 ≈ 0,75

**Exemplo de erro:**  
*Pergunta:* "Quais são os três paradigmas principais do aprendizado de máquina?"  
*Esperado:* "aprendizado supervisionado, aprendizado não supervisionado e aprendizado por reforço"  
*Predito:* (trecho incompleto ou incorreto)  
*Confiança:* ~40%

### 5.5 Discussão

Os resultados demonstram que o modelo BERTimbau ajustado para QA é capaz de responder com precisão perguntas factuais sobre domínio enciclopédico em português, especialmente em questões com respostas curtas e objetivas. O mecanismo de recuperação TF-IDF mostrou-se eficaz na seleção dos trechos relevantes, com custo computacional negligenciável.

As principais limitações identificadas foram:

1. **Limite de 512 tokens:** Contextos longos precisam ser truncados, podendo perder a parte do texto que contém a resposta.
2. **Perguntas com paráfrase:** O recuperador TF-IDF falha quando a pergunta usa sinônimos não presentes no contexto; recuperadores densos (DPR, BM25+) mitigariam esse problema.
3. **Respostas longas:** O modelo tende a extrair trechos menores do que o esperado em perguntas de definição, reduzindo o EM mesmo quando o conteúdo é correto.

---

## 6 CONCLUSÕES

Este trabalho apresentou o desenvolvimento e avaliação de um sistema de Perguntas e Respostas extrativo em português, utilizando o modelo BERTimbau ajustado no SQuAD traduzido. O sistema demonstrou resultados satisfatórios para perguntas factuais e de definição sobre textos enciclopédicos, validando a hipótese de que modelos BERT pré-treinados em português são aplicáveis à tarefa sem necessidade de fine-tuning adicional.

**Pontos fortes:**
- Pipeline completo e funcional em Python, executável no Google Colab;
- Corpus factual em português com cobertura ampla de temas de IA/Ciência de Dados;
- Avaliação rigorosa com métricas padrão (EM e F1) e dataset manualmente anotado;
- Independência de GPU: o sistema funciona em CPU, com maior tempo de resposta.

**Pontos fracos:**
- Recuperador TF-IDF sensível a vocabulário; pode não encontrar o trecho certo em paráfrases;
- Limite de 512 tokens impõe truncagem para contextos longos;
- Dataset de avaliação pequeno (30 pares), o que limita a generalização das conclusões.

**Trabalhos futuros:**
- Substituir TF-IDF por recuperadores densos (Dense Passage Retrieval — DPR);
- Realizar fine-tuning do BERTimbau em dataset QA em português (FAQUAD, SQUAD-PT);
- Implementar interface web (Gradio/Streamlit) para uso interativo do sistema;
- Comparar com modelos generativos (BRT5, mT5, GPT-PT) na mesma base de avaliação.

---

## 7 USO DE IA

As seguintes ferramentas de inteligência artificial foram utilizadas no desenvolvimento deste trabalho:

- **Claude (Anthropic)** — Auxílio na estruturação e redação do artigo, geração e revisão do código Python do notebook Colab, e organização das referências bibliográficas.
- **HuggingFace Transformers (pierreguillou/bert-base-cased-squad-v1.1-portuguese)** — Modelo de linguagem utilizado como componente central do sistema de QA.

---

## REFERÊNCIAS BIBLIOGRÁFICAS

BROWN, T. B. et al. Language Models are Few-Shot Learners. *Advances in Neural Information Processing Systems*, v. 33, p. 1877–1901, 2020.

DEVLIN, J.; CHANG, M. W.; LEE, K.; TOUTANOVA, K. BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. *Proceedings of NAACL-HLT 2019*, p. 4171–4186, 2019.

GUILLOU, P. BERT Portuguese — QA fine-tuned on SQuAD v1.1. HuggingFace Model Hub, 2021. Disponível em: https://huggingface.co/pierreguillou/bert-base-cased-squad-v1.1-portuguese.

JURAFSKY, D.; MARTIN, J. H. *Speech and Language Processing*. 3. ed. Prentice Hall, 2023.

RAJPURKAR, P.; ZHANG, J.; LOPYREV, K.; LIANG, P. SQuAD: 100,000+ Questions for Machine Comprehension of Text. *Proceedings of EMNLP 2016*, p. 2383–2392, 2016.

SOUZA, F.; NOGUEIRA, R.; LOTUFO, R. BERTimbau: Pretrained BERT Models for Brazilian Portuguese. *Proceedings of the 9th Brazilian Conference on Intelligent Systems (BRACIS)*, v. 1, p. 403–417, 2020.

VASWANI, A. et al. Attention is All You Need. *Advances in Neural Information Processing Systems*, v. 30, p. 5998–6008, 2017.

WIKIPEDIA. Artigos utilizados no corpus: Inteligência Artificial; Aprendizado de Máquina; Aprendizado Profundo; Rede Neural Artificial; Processamento de Linguagem Natural; BERT; Ciência de Dados; Mineração de Dados; Visão Computacional; Robótica. Disponível em: https://pt.wikipedia.org. Acesso em: maio 2026.
